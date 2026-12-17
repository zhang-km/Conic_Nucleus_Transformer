"""Build variable-length bags of nuclei from aligned CoNIC arrays."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from skimage.measure import regionprops
from torch.nn.utils.rnn import pad_sequence


def read_region_ids(patch_info_csv):
    """Recover source-region IDs from CoNIC names such as consep_1-0000."""
    with Path(patch_info_csv).open(newline="") as handle:
        names = [row["patch_info"] for row in csv.DictReader(handle)]
    regions = []
    for name in names:
        region, separator, tile = name.strip().rpartition("-")
        if not separator or not region or not tile.isdigit():
            raise ValueError(f"Unexpected CoNIC patch name: {name!r}")
        regions.append(region)
    return np.asarray(regions)


def split_by_region(
    region_ids, 
    *, 
    validation_fraction=0.2, 
    seed=42
):
    """Return patch indices with disjoint source regions."""
    groups = np.asarray(region_ids)
    unique = np.unique(groups)
    if groups.ndim != 1 or len(unique) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("Provide at least two source regions and a validation fraction in (0, 1).")
    count = max(1, min(len(unique) - 1, round(len(unique) * validation_fraction)))
    validation_groups = np.random.default_rng(seed).permutation(unique)[:count]
    validation = np.isin(groups, validation_groups)
    return np.flatnonzero(~validation), np.flatnonzero(validation)


def load_nucleus_features(path, columns):
    """Load a named feature block keyed by (patch_index, instance_id)."""
    features = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["patch_index"]), int(row["instance_id"])
            if key in features:
                raise ValueError(f"Duplicate feature row for nucleus {key}.")
            values = np.asarray([float(row[column]) for column in columns], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite features for nucleus {key}.")
            features[key] = values
    return features


class CoNICDataset(Dataset):
    """One sample per nonempty selected patch.

    Built-in feature blocks:
        shape (8): log1p area, perimeter and both axis lengths, then
            eccentricity, circularity, solidity, and a tile-border flag.
        orientation (2): strength-weighted cos(2 * angle) and sin(2 * angle).
        intensity (6): RGB means followed by RGB standard deviations.

    External blocks such as "volta" and "texture" use the supplied vector
    width. Cell type and centroid coordinates are returned separately.
    Coordinates are stored in pixel units.
    Dense features are cached per patch in memory after their first use.
    """

    def __init__(
        self, 
        data_root, 
        patch_indices, 
        *, 
        feature_blocks=(), 
        external_features=None,
        num_cell_types=6,
    ):
        root = self.root = Path(data_root)
        self.labels = np.load(root / "labels.npy", mmap_mode="r", allow_pickle=False)
        if (self.labels.ndim != 4 or self.labels.shape[-1] != 2
                or not np.issubdtype(self.labels.dtype, np.integer)):
            raise ValueError("labels.npy must be an integer array with shape (N, H, W, 2).")
        if not isinstance(num_cell_types, int) or num_cell_types < 1:
            raise ValueError("num_cell_types must be a positive integer.")
        self.num_cell_types = num_cell_types
        self.feature_blocks = tuple(feature_blocks)
        if len(set(self.feature_blocks)) != len(self.feature_blocks):
            raise ValueError("Feature block names must be unique.")
        self.external_features = external_features or {}
        for name in self.feature_blocks:
            if name not in ("shape", "orientation", "intensity") and name not in self.external_features:
                raise ValueError(f"No feature table supplied for {name!r}.")

        self.images = None
        if "intensity" in self.feature_blocks:
            self.images = np.load(root / "images.npy", mmap_mode="r", allow_pickle=False)
            if self.images.shape != (*self.labels.shape[:3], 3):
                raise ValueError("images.npy must contain RGB patches aligned with labels.npy.")
        self.indices = []
        for index in patch_indices:
            if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.labels):
                raise ValueError(f"Invalid patch index {index!r}.")
            if (self.labels[index, ..., 0] > 0).any():
                self.indices.append(int(index))
        if not self.indices:
            raise ValueError("No selected patches contain annotated nuclei.")
        self.cache = {}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        if index not in self.cache:
            self.cache[index] = self._read_patch(index)
        return self.cache[index]

    def _read_patch(self, index):
        instance_map, type_map = np.moveaxis(self.labels[index], -1, 0)
        y, x = np.nonzero(instance_map > 0)
        ids, groups = np.unique(instance_map[y, x], return_inverse=True)
        counts = np.bincount(groups)
        positions = np.column_stack((np.bincount(groups, weights=x),
                                     np.bincount(groups, weights=y))) / counts[:, None]
        order = np.argsort(groups, kind="stable")
        pixels = np.split(order, np.cumsum(counts)[:-1])
        types = []
        blocks = {name: [] for name in self.feature_blocks}
        for instance_id, selection in zip(ids, pixels):
            yi, xi = y[selection], x[selection]
            votes = type_map[yi, xi]
            candidates, frequencies = np.unique(votes[votes > 0], return_counts=True)
            type_id = int(candidates[frequencies.argmax()]) if len(candidates) else 0
            types.append(type_id if 1 <= type_id <= self.num_cell_types else 0)
            for name in self.feature_blocks:
                if name == "shape":
                    values = nucleus_shape_features(yi, xi, instance_map.shape)
                elif name == "orientation":
                    angle, strength = nucleus_orientation(xi, yi)
                    values = strength * np.array([np.cos(2 * angle), np.sin(2 * angle)])
                elif name == "intensity":
                    values = nucleus_intensity_features(self.images[index, yi, xi])
                else:
                    values = self.external_features[name][index, int(instance_id)]
                blocks[name].append(values)
        return {
            "patch_index": index,
            "instance_ids": torch.as_tensor(ids.astype(np.int64)),
            "types": torch.tensor(types, dtype=torch.long),
            "positions": torch.as_tensor(positions, dtype=torch.float32),
            "features": {name: torch.as_tensor(np.stack(values), dtype=torch.float32)
                         for name, values in blocks.items()},
        }


def nucleus_orientation(x, y):
    """Return the major-axis angle in [0, pi) and its strength in [0, 1].

    Pass foreground pixel coordinates, with x rightward and y downward.
    Angles increase clockwise from horizontal in image coordinates. A
    strength of zero denotes an undefined axis, with angle returned as zero.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.ndim != 1 or y.shape != x.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Provide equally sized, nonempty vectors of finite pixel coordinates.")

    dx, dy = x - x.mean(), y - y.mean()
    xx, yy, xy = dx @ dx, dy @ dy, dx @ dy
    spread = xx + yy
    if spread == 0:
        return 0.0, 0.0
    axis = xx - yy
    strength = np.hypot(axis, 2 * xy) / spread
    if strength <= np.finfo(float).eps:
        return 0.0, 0.0
    angle = (0.5 * np.arctan2(2 * xy, axis)) % np.pi
    return float(angle), float(np.clip(strength, 0, 1))


def nucleus_shape_features(y, x, image_shape):
    """Return the eight shape features for the foreground pixels of one nucleus."""
    mask = np.zeros((y.max() - y.min() + 1, x.max() - x.min() + 1), dtype=np.uint8)
    mask[y - y.min(), x - x.min()] = 1
    region = regionprops(mask)[0]
    perimeter = region.perimeter
    circularity = 4 * np.pi * region.area / perimeter**2 if perimeter else 0.0
    border = (x.min() == 0 or y.min() == 0
              or x.max() == image_shape[1] - 1 or y.max() == image_shape[0] - 1)
    return np.array([np.log1p(region.area), np.log1p(perimeter),
                     np.log1p(region.axis_major_length), np.log1p(region.axis_minor_length),
                     region.eccentricity, circularity, region.solidity, border])


def nucleus_intensity_features(rgb_pixels):
    """Return RGB means followed by population standard deviations."""
    rgb = np.asarray(rgb_pixels, dtype=np.float32)
    return np.concatenate((rgb.mean(axis=0), rgb.std(axis=0)))


def fit_feature_statistics(dataset):
    """Fit per-feature means/scales on training patches only."""
    totals, squares = {}, {}
    count = 0
    for sample in dataset:
        count += len(sample["types"])
        for name, values in sample["features"].items():
            if name == "orientation":
                continue
            values = values.double()
            totals[name] = totals.get(name, 0) + values.sum(0)
            squares[name] = squares.get(name, 0) + values.square().sum(0)
    stats = {}
    for name, total in totals.items():
        mean = total / count
        std = (squares[name] / count - mean.square()).clamp_min(0).sqrt()
        std = torch.where(std > 1e-6, std, 1.0)
        if name == "shape":  # Keep the tile-border indicator binary.
            mean[-1], std[-1] = 0, 1
        stats[name] = mean.float(), std.float()
    return stats


class PadNucleusBags:
    """Pad patch bags and apply shared training-set feature statistics."""

    def __init__(self, statistics=None):
        self.statistics = statistics or {}

    def __call__(self, samples):
        types = pad_sequence([sample["types"] for sample in samples], batch_first=True)
        positions = pad_sequence([sample["positions"] for sample in samples], batch_first=True)
        lengths = torch.tensor([len(sample["types"]) for sample in samples])
        mask = torch.arange(types.shape[1])[None, :] < lengths[:, None]
        features = {}
        for name in samples[0]["features"]:
            values = [sample["features"][name] for sample in samples]
            if name in self.statistics:
                mean, std = self.statistics[name]
                values = [(value - mean) / std for value in values]
            features[name] = pad_sequence(values, batch_first=True)
        return {"types": types, "positions": positions, "mask": mask,
                "features": features, "patch_index": torch.tensor(
                    [sample["patch_index"] for sample in samples])}

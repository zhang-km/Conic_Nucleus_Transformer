"""Region-held-out probes and within-patch controls for CoNIC embeddings."""

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from modules.training_validation import _to_device, shuffle_nucleus_features


def patch_spatial_measurements(
    positions_um, 
    types, 
    *, 
    radii_um, 
    type_pairs,
    min_neighbors=5, 
    min_expected=2.0
):
    """Return centroid statistics and pair enrichment relative to random labeling."""
    counts = np.bincount(types, minlength=7)
    composition = np.r_[len(types), counts, counts / max(1, len(types))]
    left, right = np.triu_indices(len(types), k=1)
    distances = pdist(positions_um)
    targets = {
        "mean_pair_distance_um": distances.mean() if distances.size else np.nan,
    }
    for radius in radii_um:
        nearby = distances <= radius
        targets[f"neighbor_fraction_{radius:g}um"] = (
            nearby.mean() if distances.size else np.nan
        )
        # Preserve the point pattern and class counts in the random-label expectation.
        for a, b in type_pairs:
            possible = counts[a] * counts[b] if a != b else counts[a] * (counts[a] - 1) / 2
            expected = nearby.sum() * possible / max(1, distances.size)
            first, second = types[left[nearby]], types[right[nearby]]
            observed = np.count_nonzero(
                ((first == a) & (second == b)) | ((first == b) & (second == a))
            )
            name = f"pair_{a}_{b}_log2_enrichment_{radius:g}um"
            targets[name] = (
                np.log2((observed + 0.5) / (expected + 0.5))
                if nearby.sum() >= min_neighbors and expected >= min_expected else np.nan
            )
    return composition, targets


@torch.inference_mode()
def collect_arrangement_data(
    model, 
    loader, 
    *, 
    device, 
    radii_um=(15, 30, 60), 
    type_pairs=((2, 3), (2, 2), (3, 3)),
    shuffle_repeats=5, 
    seed=42,
):
    """Encode original and re-labeled patches and compute aligned probe targets."""
    if shuffle_repeats < 1:
        raise ValueError("Use at least one shuffle repeat.")
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    embeddings, shuffled_embeddings, compositions, rows = [], [], [], []
    for batch in loader:
        batch = _to_device(batch, device)
        original = model.encode(batch)
        embeddings.append(original.cpu().numpy())
        shuffled = torch.stack([
            model.encode(shuffle_nucleus_features(batch, generator))
            for _ in range(shuffle_repeats)
        ], dim=1)
        shuffled_embeddings.append(shuffled[:, 0].cpu().numpy())
        distances = (1 - F.cosine_similarity(original[:, None, :], shuffled, dim=-1)).clamp(0, 2)
        positions = batch["positions"].cpu().numpy() * model.config.microns_per_pixel
        masks = batch["mask"].cpu().numpy()
        types = batch["types"].cpu().numpy()
        for i, patch_id in enumerate(batch["patch_index"].cpu().tolist()):
            composition, targets = patch_spatial_measurements(
                positions[i, masks[i]], types[i, masks[i]],
                radii_um=radii_um, type_pairs=type_pairs,
            )
            compositions.append(composition)
            rows.append({
                "patch_index": patch_id, "nuclei": int(masks[i].sum()),
                "cell_types": len(np.unique(types[i, masks[i]])),
                "mean_shuffle_cosine_distance": distances[i].mean().item(),
                **targets,
            })
    table = pd.DataFrame(rows)
    if table.empty or table["patch_index"].duplicated().any():
        raise ValueError("Evaluate a nonempty loader with each patch appearing once.")
    return table, np.stack(compositions), np.concatenate(embeddings), np.concatenate(shuffled_embeddings)


def evaluate_arrangement_probes(
    table, 
    composition, 
    embeddings, 
    shuffled_embeddings, 
    region_ids, 
    *,
    n_splits=5, 
    alpha=10.0, 
    min_patches=30,
):
    """Fit identical region-grouped ridge probes and score out-of-fold predictions.

    region_ids contains a source region for each original dataset row.
    Shuffle-control probes predict original targets from shuffled inputs.
    """
    groups = np.asarray(region_ids)[table["patch_index"].to_numpy()]
    features = {
        "composition": composition,
        "embedding": embeddings,
        "composition + embedding": np.column_stack((composition, embeddings)),
        "composition + shuffled embedding": np.column_stack((composition, shuffled_embeddings)),
    }
    targets = [name for name in table if name.startswith(("mean_pair_", "neighbor_fraction_", "pair_"))]
    scores, predictions = [], []
    for name in targets:
        keep = np.isfinite(table[name].to_numpy())
        y = table[name].to_numpy()[keep]
        group = groups[keep]
        folds = min(n_splits, len(np.unique(group)))
        if folds < 2 or len(y) < min_patches or np.ptp(y) == 0:
            continue
        splits = list(GroupKFold(folds).split(y, groups=group))
        for probe, values in features.items():
            values = values[keep]
            predicted = np.empty_like(y)
            for train, test in splits:
                estimator = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                estimator.fit(values[train], y[train])
                predicted[test] = estimator.predict(values[test])
            scores.append({
                "target": name, "probe": probe, "patches": len(y),
                "regions": len(np.unique(group)), "r2": r2_score(y, predicted),
                "mae": mean_absolute_error(y, predicted),
                "rmse": np.sqrt(mean_squared_error(y, predicted)),
            })
            predictions.append(pd.DataFrame({
                "target": name, "probe": probe, "patch_index": table["patch_index"].to_numpy()[keep],
                "region": group, "observed": y, "predicted": predicted,
            }))
    if not scores:
        raise ValueError("No targets have enough valid patches and source regions to probe.")
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


@torch.inference_mode()
def evaluate_type_sensitivity(
    model, 
    loader, 
    *, 
    device, 
    repeats=5, 
    seed=42
):
    """Compare matched label edits, keeping coordinates and continuous features fixed."""
    if model.type_embedding is None:
        raise ValueError("This checkpoint was trained without cell-type embeddings.")
    if repeats < 1:
        raise ValueError("repeats must be at least one.")
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for batch in loader:
        batch = _to_device(batch, device)
        types = batch["types"]
        known = batch["mask"] & (types >= 1) & (types <= 6)
        original = model.encode(batch)
        for repeat in range(repeats):
            shuffled = shuffle_nucleus_features(
                {**batch, "mask": known, "features": {}}, generator,
            )["types"]
            changed = known & (shuffled != types)
            eligible = changed.any(dim=1)
            if not eligible.any():
                continue

            # Choose a label least represented among the edited nuclei. Assign
            # it to all edited nuclei except those already of that type, which
            # receive the next label. This changes the histogram and edit count
            # stays exactly matched to the shuffle.
            labels = torch.arange(1, 7, device=types.device)
            counts = ((types[..., None] == labels) & changed[..., None]).sum(dim=1)
            destination = counts.argmin(dim=1, keepdim=True) + 1
            replacement = torch.where(types == destination, destination % 6 + 1, destination)
            composition_changed = torch.where(changed, replacement, types)

            distances = []
            for perturbed in (shuffled, composition_changed):
                embedding = model.encode({**batch, "types": perturbed})
                # Half the squared chord length equals cosine distance for
                # unit vectors and avoids subtracting two nearly equal values.
                distance = (
                    F.normalize(original.double(), dim=1) - F.normalize(embedding.double(), dim=1)
                ).square().sum(dim=1) / 2
                distances.append(distance[eligible].cpu().tolist())
            patch_ids = batch["patch_index"][eligible].cpu().tolist()
            fractions = (changed.sum(dim=1)[eligible] / known.sum(dim=1)[eligible]).cpu().tolist()
            rows.extend(
                (patch, repeat, fraction, shuffle_distance, composition_distance)
                for patch, fraction, shuffle_distance, composition_distance
                in zip(patch_ids, fractions, *distances)
            )
    return pd.DataFrame(rows, columns=[
        "patch_index", "repeat", "fraction_known_labels_changed",
        "shuffle_distance", "composition_change_distance",
    ])

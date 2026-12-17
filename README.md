# Conic Spatial Architecture

The project starts from annotated colorectal histology patches. Each patch is a bag of nuclei, with one token per nucleus. The planned MIL transformer combines a nucleus-type embedding with a positional encoding of its centroid and pools the tokens into one embedding per patch. The planned VICReg stage compares embeddings from two augmented views of each patch using a shared encoder.

The notebook uses the six CoNIC annotation classes. Epithelial nuclei can include both benign and malignant cells. Connective tissue is a broad class, and CoNIC has no separate macrophage label. The example architecture categories in the project diagram would need separate annotations or evaluation.

## Run in VS Code with Colab

1. Install the [Google Colab extension](https://marketplace.visualstudio.com/items?itemName=google.colab) in VS Code.
2. Open the notebook and choose **Select Kernel → Colab → Auto Connect**.
3. Run all cells for the synthetic demo. The setup cell should print `Kernel: Google Colab`. A CPU runtime is sufficient.
4. For real data, use **Colab: Mount Google Drive to Server…** from the VS Code Command Palette. Run the generated mount cell before the notebook setup cell, then set `DATA_ROOT` to your Drive folder, such as `Path("/content/drive/MyDrive/conic")`. Rerun from setup onward.

<!-- The inputs follow the [CoNIC format](https://github.com/TissueImageAnalytics/CoNIC). Images have shape `(N, H, W, 3)`. Labels have shape `(N, H, W, 2)`, with instance IDs followed by type IDs. The loader memory-maps the arrays and samples up to `MAX_PATCHES` patches. Distances use pixels and are calculated within each patch.

- `<source>_patch_summary.csv` has one row per sampled patch, with the bag size, counts per class, and median nearest-neighbor distance.
- `<source>_nuclei.csv` has one row per nucleus, with the patch index, instance ID, class, and pixel and normalized centroid coordinates. Group by patch index within an export to recover the bags. Patch indices refer to rows of the input arrays.

Outputs go to `/content/outputs` on Colab and `outputs/` relative to the working directory on a local kernel. Set `OUTPUT_DIR` to a mounted Drive path to retain remote outputs after the runtime ends.

## Train a patch encoder

[02_train_conic.ipynb](02_train_conic.ipynb) trains a compact CoNIC encoder with region-grouped validation and saves each fit to a configuration-named, timestamped run folder. Set `LOG_EVERY` to change how often the notebook prints training and validation metrics. The `fit` function saves artifacts when passed `output_root` and records every started fit in that dataset's `outputs/runs.csv`. The `output_dir` column contains the run folder name only. External features are recorded by enabled block name and dimension.

The training code is separate from the notebook. The notebooks look for the Python modules in `modules/` locally and `/content/modules` on Colab. The modules use NumPy and PyTorch 2.x. The optional shape block also uses scikit-image. Start with a small batch, particularly for relative-distance attention, whose memory use grows quadratically with the largest nucleus count in the batch.

For arrays made by Notebook 01, Notebook 02 fetches a missing `patch_info.csv` from the same mirror and saves it next to the arrays. For custom arrays or subsets, supply a `patch_info.csv` in the same row order. The code groups tiles by original image region. If you have reliable patient IDs, pass those to `split_by_region` to keep every patient's regions together.

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("modules").resolve()))

import torch
from torch.utils.data import DataLoader

from data_preparation import (
    CoNICDataset, PadNucleusBags, fit_feature_statistics, read_region_ids, split_by_region,
)
from models import ModelConfig, NucleusTransformer
from training_validation import TrainConfig, extract_embeddings, fit

root = Path("/content/drive/MyDrive/conic")
regions = read_region_ids(root / "patch_info.csv")
train_ids, validation_ids = split_by_region(regions, seed=42)
blocks = ("shape",)
train_data = CoNICDataset(root, train_ids, feature_blocks=blocks)
validation_data = CoNICDataset(root, validation_ids, feature_blocks=blocks)
if len(regions) != len(train_data.labels):
    raise ValueError("Patch metadata and arrays must have the same number of rows.")

statistics = fit_feature_statistics(train_data)
collate = PadNucleusBags(statistics)
batch_size = min(16, len(train_data))
train_loader = DataLoader(
    train_data, batch_size=batch_size, shuffle=True, collate_fn=collate,
    drop_last=len(train_data) % batch_size == 1,
    generator=torch.Generator().manual_seed(42),
)
validation_loader = DataLoader(validation_data, batch_size=16, collate_fn=collate)
torch.manual_seed(42)
# Choose one geometry explicitly for each run: "none", "absolute", or "relative_distance".
model_config = ModelConfig(
    geometry="absolute",
    use_cell_type=True,
    feature_dims={name: values.shape[-1] for name, values in train_data[0]["features"].items()},
    feedforward_dropout=0.0,  # Try 0.1 to regularize transformer updates.
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = NucleusTransformer(model_config)
history = fit(model, train_loader, validation_loader, TrainConfig(), device=device)
patch_ids, embeddings = extract_embeddings(model, validation_loader, device=device)
print(model_config.name, embeddings.shape, history[-1])
```

The validation report includes the three VICReg terms and the mean cosine distance between each original embedding and an embedding with its nucleus features shuffled across fixed positions. This measures spatial sensitivity. To assess specific tissue structures, use the exported patch IDs to join the embeddings to independently calculated targets, such as typed motif counts, MPH summaries, or matched gland annotations. Reserve a separate group of regions or patients for a final test if you use the validation set to select a model.

To use a frozen encoder such as VOLTA, load its vectors with `load_nucleus_features(path, columns)`. The CSV should have one row per nucleus and keys `patch_index` and `instance_id`. Pass `external_features={"volta": table}` to both datasets and include `"volta"` in `blocks`. Set `use_cell_type=False` and use only the VOLTA block for an appearance-only comparison. Texture vectors can use the same interface.

To include nuclear orientation, set `blocks = ("shape", "orientation")`. The two orientation channels encode the major axis modulo 180° and are weighted by how elongated the mask is. They use the image axes, so rotating the patch changes the orientation inputs.

## Evaluate a saved run

Open [03_evaluate_conic.ipynb](03_evaluate_conic.ipynb) and set `RUN_DIR` to a completed fitting run. Point `DATA_ROOT` at the original CoNIC arrays and `patch_info.csv`. The notebook loads the saved validation split and encoder, plots losses and embedding diagnostics, and compares spatial probes with composition and shuffle controls. For Colab, make `arrangement_testing.py` available alongside the training modules.

## Lizard 512 × 512 workflow

Start with the extracted original regions from [Notebook 04](04_inspect_lizard.ipynb).
Use [Notebook 05](05_prepare_lizard_512.ipynb) to build aligned tile arrays and a coordinate manifest,
[Notebook 06](06_train_lizard_512.ipynb) to fit VICReg on a source-region split, and
[Notebook 07](07_evaluate_lizard_512.ipynb) to evaluate a completed run.
For Colab, mount Drive and place the Python modules in the configured module directory.
Export RGB in Notebook 05 if you plan to enable intensity features.

### Run CoNIC Training and Inspection from the Terminal

Run from the repository root with the Python environment used for training.
The default objective is VICReg.

```bash
python -m modules.main_conic /path/to/conic
```

The dataset folder must contain `labels.npy` and an aligned `patch_info.csv`.
Intensity features also require `images.npy`. Save experiment overrides in a
JSON file under the `run`, `model`, and `training` keys, then pass its path.

```bash
python -m modules.main_conic /path/to/conic --config settings.json
```

For a DINOv2-style experiment, use a configuration such as:

```json
{
  "run": {
    "batch_size": 64,
    "probe_scopes": ["validation"]
  },
  "model": {
    "objective": "dinov2",
    "geometry": "absolute",
    "projector_dim": 64,
    "attention_output_dropout": 0.0,
    "attention_weight_dropout": 0.0,
    "stochastic_depth_dropout": 0.0
  },
  "training": {
    "nucleus_dropout": 0.0,
    "nucleus_mask_ratio": 0.3,
    "random_rotate_90": true,
    "random_horizontal_flip": true
  }
}
```

The CLI defaults nucleus dropout to zero when DINOv2 is selected. Set
`"objective": "vicreg"` for VICReg. Both objectives accept the same model
dropout settings. Use `"probe_scopes": []` for a quick run without spatial
probes. Each completed run saves its resolved configuration to `config.json`.

For programmatic use, import `main` and `RunConfig` from `modules.main_conic`
and call `main(run_config, model_config, train_config)`. Supply external
feature tables through `RunConfig.external_features` when using custom blocks.
The returned directory contains the checkpoint, training history, validation
embeddings, inspection plots and summaries, and region-grouped spatial probes. -->

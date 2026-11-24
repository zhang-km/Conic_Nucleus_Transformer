# Lizard spatial architecture

[01_explore_conic.ipynb](01_explore_conic.ipynb) explores patch-level nucleus counts, class composition, and centroid nearest-neighbor distances. It runs on a CPU with synthetic data by default.

## Run in VS Code with Colab

1. Install the [Google Colab extension](https://marketplace.visualstudio.com/items?itemName=google.colab) in VS Code.
2. Open the notebook and choose **Select Kernel → Colab → Auto Connect**.
3. Run all cells. For real data, make `images.npy` and `labels.npy` available on the remote runtime and set `DATA_ROOT` in the configuration cell. You can mount Google Drive through **Colab: Mount Google Drive to Server**.

The inputs follow the [CoNIC format](https://github.com/TissueImageAnalytics/CoNIC). Images have shape `(N, H, W, 3)`. Labels have shape `(N, H, W, 2)`, with instance IDs followed by type IDs. The loader memory-maps the arrays and samples up to `MAX_PATCHES` patches. Each row of the exported CSV represents one patch. Distances use pixels and are calculated within each patch.

The default output directory is `outputs/` on the running kernel. Set `OUTPUT_DIR` to a mounted Drive path to retain remote outputs after the runtime ends.

# Driver Expression Recognition under Occlusion

Adapted from [dfer-gcvit-occlusion-robustness](https://github.com/Srimonchaari/dfer-gcvit-occlusion-robustness)
by Srimonchaari Padmanabhan Babu. The method follows Saadi et al. (IEEE CVMI 2023).

## Changes in this version
- Backbone: GC-ViT Tiny by default instead of GC-ViT Base.
- Head: 256 units with LayerNorm, GELU and dropout 0.3.
- Runs on Apple Silicon (MPS) or CPU.
- Scripts added to download the data and build the HDF5 files.

## Results
No results yet for this version. `results_original/` holds the original author's
numbers for the original model.

## Setup
See [MAC_SETUP.md](MAC_SETUP.md).

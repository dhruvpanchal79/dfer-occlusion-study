# Running on a MacBook

Run every command from the project root (not from inside `extension/`).

## 1. Environment (Python 3.10)

    brew install python@3.10
    python3.10 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-mac.txt

## 2. Dataset (Kaggle: kenshiro013/kmu-fed)

    python get_dataset.py
    python build_dataset.py

`get_dataset.py` downloads the data and sorts it by emotion. If it cannot
recognise the layout, it stops and prints example file names. If Kaggle asks
you to log in, create an API token in your Kaggle account settings.
If you already downloaded it: `python get_dataset.py /path/to/folder`.

## 3. Quick test (1 fold, 1 epoch)

    export PYTORCH_ENABLE_MPS_FALLBACK=1
    FOLDS=1 EPOCHS=1 python extension/train_baseline.py
    FOLDS=1 EPOCHS=1 python extension/train_occluded.py
    FOLDS=1 python extension/evaluate.py

The first run downloads the pretrained GC-ViT weights (internet needed).
These commands overwrite files in `results/`; the original author's CSVs are kept in
`results_original/`.

## 4. Full run

    python extension/train_baseline.py
    python extension/train_occluded.py
    python extension/evaluate.py
    python extension/visualise.py

Only charts 6-8 are drawn; they use your own models and data.

If you get "MPS backend out of memory", lower BATCH_SIZE to 8 and set
ACCUM_STEPS to 8 in both training scripts.

## Changes from the original repository

- Training/evaluation use Apple's MPS backend when CUDA is absent.
- Mixed precision is enabled only on CUDA.
- FOLDS and EPOCHS can be set from the command line.
- Windows path in `KMU.py` and checkpoint folder in `matrixconKMU.py` fixed.
- Added `build_dataset.py`, `requirements-mac.txt`, this file.

Original work: Srimonchaari Padmanabhan Babu,
https://github.com/Srimonchaari/dfer-gcvit-occlusion-robustness

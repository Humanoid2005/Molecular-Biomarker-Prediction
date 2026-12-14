# Gigapath-Flash-Codebase

## Folder structure
```
config.py                     settings (biomarker, paths, model hyperparameters, training)
train.py                      10-fold rotation training
evaluate.py                   re-score a best.pth on its val / test slides
ground_truth.csv              slide labels (IDH1R132H, ATRX, p53)
Gigapath-Flash-Notebook.ipynb notebook version of the pipeline
services/
  dataloader.py               slides, patient-wise stratified folds, standardisation
  pipeline.py                 training loop (every slide read once per pass for all folds), metrics
  visualise.py                QuPath ROIs (top patches and merged regions)
  mil/                        DTFD.py, ABMIL.py, CLAM.py, model.py (shared parts)
splits/                       fold files
utils/                        patch extraction, GigaPath-flash / GigaTIME-flash embedders, env.py (.env reader)
```

## Algorithm
Frozen GigaPath-flash patch embeddings (384-d), standardised with the training slides' statistics, then one of:
- `dtfd`: DTFD-MIL: random pseudo-bags, tier-1 attention per pseudo-bag, attention-feature distillation, tier-2 attention.
- `abmil`: attention-based MIL (tanh attention).
- `clam`: CLAM-SB (attention pooling + instance clustering).

10 patient-wise folds stratified on IDH1R132H/ATRX/p53; model k tests on fold k, validates on fold k+1 and trains on
the other 8 (80/10/10). Checkpoint: the epoch with the best mean val AUC over the folds. ROIs = highest-attention patches.

## How to run
`pip install -r requirements.txt`; set `EMBEDDINGS_PATH` in `config.py`; weights as in the root README
Setup. Copy `.env.example` to `.env` (only needed by `utils/`).
```bash
python utils/extract_patches.py
python utils/gigapath-flash-embedder.py
python train.py --mil dtfd        # or abmil, clam
python evaluate.py --checkpoint metrics/<model>_<biomarker>/<timestamp>/fold_<k>/best.pth --split test
```

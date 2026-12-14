# Gigapath-Flash-GNN-Codebase

## Folder structure
```
config.py                     settings (biomarker, mode, paths, model hyperparameters, training)
train.py                      training (--mode rotate | cv | train-val)
evaluate.py                   re-score a best.pth on its val / test slides
ground_truth.csv              slide labels (IDH1R132H, ATRX, p53)
graph_properties.py           exploratory analysis of the patch-grid graph (no training)
gigatime_groups.py            exploratory analysis of GigaTIME protein groups (no training)
Gigapath-Flash-Notebook.ipynb notebook version of the pipeline
services/
  dataloader.py               slides, patient-wise stratified folds, standardisation, phenotype k-means
  pipeline.py                 training loop (rotate: every slide read and its graph built once per pass for all
                              10 folds), cross-validation, metrics
  visualise.py                QuPath ROIs
  mil/                        GNN.py (Patch-GCN), PhenotypeGNN.py (phenotype region graph), model.py
utils/                        patch extraction, GigaPath-flash / GigaTIME-flash / Phikon-v2 / ResNet-50 embedders,
                              env.py (.env reader)
```

## Algorithm
Graph MIL on frozen patch embeddings (GigaPath-flash 384-d by default):
- `gnn`: Patch-GCN: patches linked to their 8 grid neighbours, Linear 384→128, 3 GENConv layers (softmax
  aggregation, learned temperature; residual + LayerNorm), all depths concatenated, non-gated attention pooling → 2 logits.
- `phenotype_gnn`: patches assigned to 16 k-means tissue phenotypes, connected same-phenotype patches merged
  into region nodes, typed edges by phenotype pair, GEN layers, attention within each phenotype then across phenotypes.

Default mode `rotate`: 10 patient-wise stratified folds, model k tests on fold k, validates on fold k+1, trains on the
other 8; one shared checkpoint epoch (best mean val AUC). ROIs = highest-attention patches.

## How to run
`pip install -r requirements.txt`; set `EMBEDDINGS_PATH` in `config.py`; weights as in the root README
Setup. Copy `.env.example` to `.env` (only needed by `utils/`).
```bash
python utils/phikon-v2-embedder.py            # or gigapath-flash-embedder.py, resnet50-embedder.py
python train.py --model gnn --mode rotate     # or --model phenotype_gnn; --mode cv | train-val
python evaluate.py --checkpoint metrics/<model>_<biomarker>/<timestamp>/fold_<k>/best.pth --split test
```

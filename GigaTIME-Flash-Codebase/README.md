# GigaTIME-Flash-Codebase

## Folder structure
```
config.py                         settings (biomarker, NAS paths, split, model hyperparameters, staging)
train.py                          training on the fixed 70/10/20 split
evaluate.py                       re-score a best.pth on its val / test slides
ground_truth.csv                  slide labels (IDH1R132H, ATRX, p53)
services/
  dataloader.py                   slides read row-wise from the NAS, folds, standardisation
  stage.py                        background threads staging NAS reads into /dev/shm ahead of the GPU
  pipeline.py                     training loop, metrics
  visualise.py                    QuPath ROIs
  mil/                            DTFD.py, GNN.py (Patch-GCN), model.py (patch encoder)
utils/
  nas_fs_adaptor.py               reads only the needed rows of a .pth on the NAS (SMB or CIFS mount)
  extract_patches.py, gigatime-flash-embedder.py, gigatime_archs.py   patches → GigaTIME-flash maps
  gigatime-channel-summary.py     per-patch [N, 42] protein summary (used by PhenoGPR)
  download_embeddings.py, download_phikonv2_embeddings.py              copy embeddings from the NAS
  env.py                          reads NAS addresses / credentials from .env
```

## Algorithm
Input per patch: GigaTIME-flash `[16, 16, 42]` virtual-protein map (mean and max of 21 predicted protein channels per
16×16 px cell). Encoder: Conv (stride 2) → 42 channel tokens of 64 → q,k,v attention with one learned query → 64-d
patch feature. Then:
- `dtfd`: DTFD-MIL (pseudo-bags, two-tier q,k,v attention).
- `gnn`: Patch-GCN on the 8-neighbour grid, trained on connected 8000-patch regions.

Fixed 70/10/20 patient-wise stratified split (folds 0–6 train, 7 val, 8–9 test); checkpoint = best val AUC.

## How to run
`pip install -r requirements.txt`; GigaTIME-flash weights as in the root README Setup. Copy `.env.example`
to `.env` and fill it in (needed off the server, where the NAS is read over SMB). Run one
training at a time per machine (staging uses one `/dev/shm` folder).
```bash
python utils/gigatime-flash-embedder.py
python utils/gigatime-channel-summary.py
python train.py --model dtfd        # or gnn
python evaluate.py --checkpoint metrics/<model>_<biomarker>/<timestamp>/best.pth --split test
```

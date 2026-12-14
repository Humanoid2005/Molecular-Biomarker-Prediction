# PhenoGPR-Codebase

## Folder structure
```
config.py              settings (biomarker, mode, embedding / GigaTIME paths, model hyperparameters, training)
train.py               training (--mode rotate | cv | train-val)
evaluate.py            re-score a best.pth on its val / test slides
ground_truth.csv       slide labels (IDH1R132H, ATRX, p53)
services/
  dataloader.py        slides + GigaTIME protein summaries, patient-wise stratified folds, standardisation, thresholds
  pipeline.py          training loop (rotate: every slide read and propagated once per pass for all 10 folds), metrics
  visualise.py         QuPath ROIs
  group_rois.py        QuPath GeoJSON of each patch's GigaTIME protein group
  mil/                 PhenoGPR.py (model), grid.py (patch grid graph), model.py (standardisation, diagnostics)
splits/                folds_p53_all10.csv
```

## Algorithm
Input per patch: Phikon-v2 embedding (1024-d) + 21 GigaTIME protein values.
1. GPR-GNN filter on the 8-neighbour patch grid: Z = Σ_s γ_s Â^s X for scales 0–64, γ learned and signed
   (low-, high- or band-pass), then Linear + ReLU.
2. Fixed protein groups: each patch's soft membership in 21 GigaTIME protein groups (sigmoid above the 90th
   percentile) + a "none" group.
3. Non-gated attention pooling within each group ([mean ‖ std]), then attention across groups.
4. Group mixing matrix MᵀAM (which groups touch) → Linear; concatenated with the pooled feature → 2 logits.

Default mode `rotate`: 10 patient-wise stratified folds, model k tests on fold k, validates on fold k+1, trains on the
other 8; one shared checkpoint epoch (best mean val AUC). ROIs = highest-attention patches.

## How to run
`pip install -r requirements.txt`; set `EMBEDDINGS_PATH` (Phikon-v2 embeddings) and `GIGATIME_PATH`
(GigaTIME per-patch summaries) in `config.py`. No NAS access, so no `.env`.
```bash
python train.py --mode rotate
python evaluate.py --checkpoint metrics/pheno_gpr_<biomarker>/<timestamp>/fold_<k>/best.pth --split test
python -m services.group_rois --out group_rois
```

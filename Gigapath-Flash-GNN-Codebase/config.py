import os

BIOMARKER = "p53"  # "IDH1R132H", "ATRX" or "p53"
MODEL_TYPE = "gnn"
# "rotate": ROTATE_FOLDS folds over all slides (no held-out test set); model k: test = fold k, val = fold k + 1,
# train = the rest (80/10/10 with 10 folds, as IPD-Brain); every slide is tested once, test metrics pooled over
# all slides. "cv": one model per fold (val = that fold) plus the fold models' test ensemble; "train-val": one
# model with val = fold 0 and train = the other folds, an 80:20 patient-level split of the non-test slides (5 folds).
MODE = "rotate"
SEED = 42

ROOT = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_PATH = "/home/pathousr4/sriram-srikanth/gigapath_flash_embeddings"
GT_CSV_PATH = "ground_truth.csv"
PATCH_SIZE = 256  # tile side in level-0 pixels, used for the ROI squares
# Patches kept per slide (0 = all): larger slides are peeled from the tissue border inwards
# (services/dataloader.cap_patches), in training and evaluation alike. Of the 482 slides (median ~100k,
# max ~375k), 200k caps ~7% of slides and removes ~2% of all tissue.
MAX_INSTANCES = 200000
N_FOLDS = 5  # patient-level stratified cross-validation folds (test is held out first)
ROTATE_FOLDS = 10  # mode "rotate": folds over all slides

MODELS = dict(
    # Graph MIL (services/mil/GNN.py): Patch-GCN (Chen et al. 2021) on the 8-neighbour tissue grid (PATCH_SIZE px).
    # Linear(in_dim, dim) + ReLU, then `layers` GENConv layers (DeeperGCN: softmax aggregation with a learned
    # temperature, residual + LayerNorm from the second layer on); every depth concatenated, then non-gated
    # attention pooling -> Linear(., 2), cross-entropy. Every patch in training and evaluation.
    gnn=dict(in_dim=384, dim=128, layers=3, dropout=0.25, layer_dropout=0.1, patch_size=PATCH_SIZE),
    # Phenotype-aware region graph (services/mil/PhenotypeGNN.py): patches -> nearest of `clusters` k-means tissue
    # phenotypes -> connected same-phenotype patches merged into region nodes -> region graph with edges typed by
    # phenotype pair -> the Patch-GCN layers -> attention within each phenotype, then across phenotypes.
    phenotype_gnn=dict(in_dim=384, dim=128, layers=3, clusters=16, dropout=0.25, layer_dropout=0.1,
                       patch_size=PATCH_SIZE),
    # Inputs are always standardised per dimension with the training slides' mean and std (saved in the checkpoint).
)
# phenotype_gnn: k-means sample per fold, `patches` random patches from each of `slides` random training slides
# (services/dataloader.fit_phenotypes; fable5.2-attempts' codebook recipe). Dropped after fitting.
PHENOTYPES = dict(slides=48, patches=3000)
# As in IPD-Brain's Main_DTFD_MIL.py: Adam, one step per slide, lr x lr_decay at epoch lr_step; the checkpoint
# is the epoch with the best val AUC; training stops after patience epochs without a better one, but not
# before min_epochs. Validation and the checkpoint use the raw weights (ema_decay=None), as in DTFD-MIL and
# IPD-Brain: at 0.999 per step and ~77 steps per epoch the EMA was still 93% the initial weights after epoch 1.
# slides_per_step: slides whose gradients are averaged per optimizer step (1 = original, one step per slide).
# slides_per_step=64: the per-slide p53 gradients only share a direction when enough slides are averaged
# (weight-space-trials/coherence.py, at init on folds 1-4): the mean gradients of two disjoint balanced halves
# of 24 slides had cosine -0.08 +- 0.15 (no shared direction), of 60 slides +0.35 +- 0.15. From the gradient
# coherence (~0.009), a step of B slides is ~B * 0.009 signal to noise: ~3% shared signal at 4 slides (every
# earlier run, which all memorised: val AUC 0.53 once train AUC > 0.7, 32 of 44 search runs), ~35% at 64.
# lr 2e-4 = 1e-4 * sqrt(64 / 16) (square-root scaling for Adam with a larger batch).
# min_epochs 10, patience 10: at 64 slides per step the folds' shared gradient direction is used up by epoch ~3
# (weight-space-trials/fold_alignment.py) and fold 0 val loss rose from epoch 5; later epochs only fit the training
# patients, so running to epoch 85+ costs time without changing the checkpoint (the best val epoch).
TRAIN = dict(epochs=50, lr=2e-4, weight_decay=1e-4, lr_step=90, lr_decay=0.2, patience=10, min_epochs=10,
             ema_decay=None, slides_per_step=64)

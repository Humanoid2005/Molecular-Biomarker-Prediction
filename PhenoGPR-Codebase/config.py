import os

BIOMARKER = "p53"  # "IDH1R132H", "ATRX" or "p53"
MODEL_TYPE = "pheno_gpr"
# "rotate": ROTATE_FOLDS folds over all slides (no held-out test set); model k: test = fold k, val = fold k + 1,
# train = the rest (80/10/10 with 10 folds, as IPD-Brain); every slide is tested once, test metrics pooled over
# all slides. "cv": one model per fold (val = that fold) plus the fold models' test ensemble; "train-val": one
# model with val = fold 0 and train = the other folds, an 80:20 patient-level split of the non-test slides (5 folds).
MODE = "rotate"
SEED = 42

ROOT = os.path.dirname(os.path.abspath(__file__))
# Phikon-v2 (owkin/phikon-v2, CLS token, 1024-d; Gigapath-Flash-GNN-Codebase/utils/phikon-v2-embedder.py)
EMBEDDINGS_PATH = "/home/pathousr4/sriram-srikanth/phikon-v2-embeddings"
GT_CSV_PATH = "ground_truth.csv"
PATCH_SIZE = 256  # tile side in level-0 pixels, used for the ROI squares
# Patches kept per slide (0 = all): larger slides are peeled from the tissue border inwards
# (services/dataloader.cap_patches), in training and evaluation alike. Of the 482 slides (median ~100k,
# max ~375k), 200k caps ~7% of slides and removes ~2% of all tissue.
MAX_INSTANCES = 200000
N_FOLDS = 5  # patient-level stratified cross-validation folds (test is held out first)
ROTATE_FOLDS = 10  # mode "rotate": folds over all slides

# GigaTIME-flash per-patch protein summaries (GigaTIME-Flash-Codebase/utils/gigatime-channel-summary.py, [N, 42]:
# 0-20 mean over cells of the mean channels, 21-41 max over cells of the max channels). PROTEIN_COLUMNS: the
# columns used, [start, stop): (0, 21) = the mean version (gigatime_groups.py: cleaner groups than the max
# version, whose CK / DAPI groups held 27-36% of the patches).
GIGATIME_PATH = "/home/pathousr4/sriram-srikanth/gigatime-channel-weights"
PROTEIN_COLUMNS = (0, 21)

MODELS = dict(
    # services/mil/PhenoGPR.py: GPR-GNN filter (learned signed gamma over the propagation scales of the
    # 8-neighbour grid) on the Phikon-v2 embeddings, then attention pooling within fixed GigaTIME protein
    # groups (sigmoid memberships, threshold = the training `quantile` per protein, plus a "none" group),
    # [mean || std] per group, attention across groups, + the group mixing matrix -> Linear(., 2), cross-entropy.
    pheno_gpr=dict(in_dim=1024, proteins=PROTEIN_COLUMNS[1] - PROTEIN_COLUMNS[0], dim=128,
                   scales=(0, 1, 2, 4, 8, 16, 32, 64), alpha=0.1, quantile=0.9, dropout=0.25, patch_size=PATCH_SIZE),
    # Inputs (embeddings and proteins) are standardised per dimension with the training slides' mean and std
    # (saved in the checkpoint).
)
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
# gamma_lr: the GPR filter's gamma (8 values, init ~0.25 ... 0.0003) moved by <= 0.01 in the Phikon-v2 rotate run at
# lr 2e-4 (~6 steps per epoch); GPR-GNN (Chien et al. 2021) trains it at lr 0.002-0.05 without weight decay.
TRAIN = dict(epochs=50, lr=2e-4, weight_decay=1e-4, lr_step=90, lr_decay=0.2, patience=10, min_epochs=10,
             ema_decay=None, slides_per_step=64, gamma_lr=2e-2)

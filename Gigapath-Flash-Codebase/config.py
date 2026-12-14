import os

BIOMARKER = "p53"  # "IDH1R132H", "ATRX" or "p53"
MODEL_TYPE = "dtfd"  # train.py --mil default: "dtfd", "abmil" or "clam"
SEED = 42

ROOT = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_PATH = "/home/pathousr4/sriram-srikanth/gigapath_flash_embeddings"  # server copy, as in the GNN codebase
GT_CSV_PATH = os.path.join(ROOT, "ground_truth.csv")
PATCH_SIZE = 256  # tile side in level-0 pixels, used for the ROI squares
# Patches kept per slide (0 = all): larger slides are peeled from the tissue border inwards
# (services/dataloader.cap_patches), in training and evaluation alike. Of the 482 slides (median ~100k,
# max ~375k), 200k caps ~7% of slides and removes ~2% of all tissue.
MAX_INSTANCES = 200000
# 10-fold rotation over all slides (no held-out test set): model k tests on fold k, validates on fold k + 1 and
# trains on the other 8 (80/10/10, as IPD-Brain); every slide is tested once.
N_FOLDS = 10

MODELS = dict(
    # DTFD-MIL (services/mil/DTFD.py) with the IPD-Brain settings (github.com/CancerDiag/IPD-Brain, same
    # dataset; p53 AUC 73.3 +- 8.6): encoder in_dim -> dim, one-head nn.MultiheadAttention pooling,
    # num_bags (numGroup 4) random pseudo-bags per slide. Training only: train_patches random patches per
    # slide and step, as in the P4 pipeline (0 = all patches, as in IPD-Brain).
    # dropout: on the encoder output, tier 2's input and before both classifiers (training only).
    # Both tiers output 2 class logits, trained with nn.CrossEntropyLoss(label_smoothing=label_smoothing).
    # Training only: manifold mixup with the previous slide, lambda ~ Beta(mixup_alpha, mixup_alpha) (0 = off);
    # no tier-1 loss on a positive slide's pseudo-bags with p(class 1) < asl_threshold, except its top bag (0 = off).
    dtfd=dict(in_dim=384, dim=128, num_bags=4, train_patches=8000, dropout=0.5, label_smoothing=0.1,
              mixup_alpha=0.4, asl_threshold=0.2, attention_dropout=0.5),
    # attention_dropout: dropout on the tier-1 attention weights (training only; 0 = off).
    # ABMIL (services/mil/ABMIL.py; Ilse et al. 2018, tanh attention, not gated): fc in_dim -> dim (L = 500),
    # attention hidden attention_dim (D = 128), dropout after the fc. All patches, cross-entropy on 2 logits.
    abmil=dict(in_dim=384, dim=500, attention_dim=128, dropout=0.25),
    # CLAM-SB (services/mil/CLAM.py; Lu et al. 2021, Attn_Net gate=False): size "small" (dim 512, attention_dim
    # 256), dropout 0.25, instance clustering on the k_sample top / bottom attended patches, loss =
    # bag_weight * bag CE + (1 - bag_weight) * instance CE. All patches.
    clam=dict(in_dim=384, dim=512, attention_dim=256, dropout=0.25, k_sample=8, bag_weight=0.7),
    # Inputs are always standardised per dimension with the training slides' mean and std (saved in the checkpoint).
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
# patience / min_epochs 5 (were 10): early stopping is on the mean val AUC over the folds, less noisy than one
# fold's, and every epoch is a ~1.8 h pass over the NAS (~11.7 MB/s).
TRAIN = dict(epochs=50, lr=2e-4, weight_decay=1e-4, lr_step=90, lr_decay=0.2, patience=5, min_epochs=5,
             ema_decay=None, slides_per_step=64)
# Training reads every slide once per pass (services/pipeline.train_cross_validation); each pass trains
# CV_EPOCHS_PER_PASS epochs of every fold (two sampler draws, fresh random patches each), so a run reads the
# NAS half as often. The checkpoint is chosen every CV_EPOCHS_PER_PASS epochs. 1 = one epoch per pass.
CV_EPOCHS_PER_PASS = 2

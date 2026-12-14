import os

BIOMARKER = "p53"  # "IDH1R132H", "ATRX" or "p53"
MODEL_TYPE = "dtfd"
SEED = 42

ROOT = os.path.dirname(os.path.abspath(__file__))
# GigaTIME-flash embeddings (~1 TB) stay on the EHRC NAS. On the server they are read through its kernel
# CIFS mount (only the rows used, readahead off: utils/nas_fs_adaptor.open_file), 2.2x faster than the Python
# SMB client; elsewhere over SMB with smbprotocol ("//server/share/..." paths, credentials from .env).
_MOUNT = "/home/pathousr4/sriram-srikanth/ehrc_nas_mount/gigatime-flash-embeddings"
if os.path.isdir(_MOUNT):
    EMBEDDINGS_PATH = _MOUNT
else:
    from utils.env import nas  # the NAS address and share are in .env
    _ip, _share = nas("EHRC")[:2]
    EMBEDDINGS_PATH = f"//{_ip}/{_share}/sriram-srikanth/gigatime-flash-embeddings"
GT_CSV_PATH = os.path.join(ROOT, "ground_truth.csv")
PATCH_SIZE = 256  # tile side in level-0 pixels, used for the ROI squares
# Patches kept per slide (0 = all): larger slides are peeled from the tissue border inwards
# (services/dataloader.cap_patches), in training and evaluation alike. Of the 482 slides (median ~100k,
# max ~375k), 200k caps ~7% of slides and removes ~2% of all tissue.
MAX_INSTANCES = 200000
# Fixed 70/10/20 split (train.py): N_FOLDS patient-level stratified folds (splits/folds_<biomarker>_all10.csv);
# VAL_FOLDS are the val slides, TEST_FOLDS the test slides, the other folds train.
N_FOLDS = 10
VAL_FOLDS = (7,)
TEST_FOLDS = (8, 9)

MODELS = dict(
    # DTFD-MIL (services/mil/DTFD.py) with the IPD-Brain settings (github.com/CancerDiag/IPD-Brain, same
    # dataset; p53 AUC 73.3 +- 8.6): encoder (services/mil/model.Encoder) from the [16, 16, in_dim] GigaTIME-flash
    # maps (21 proteins x mean/max = 42 channels) -> dim 64, q,k,v attention pooling (key width attn_dim),
    # num_bags (numGroup 4) random pseudo-bags per slide. Training only: train_patches random patches per
    # slide and step, as in the P4 pipeline (0 = all patches, as in IPD-Brain); only these are read from the NAS.
    # Encoder: [16, 16, 42] -> conv -> [8, 8, 42] -> 42 tokens of 64 -> attention over the 42 -> 64 (= dim).
    # attention_dropout: on the tier-1 attention weights (services/mil/DTFD.py).
    dtfd=dict(in_dim=42, dim=64, attn_dim=128, num_bags=4, train_patches=8000, attention_dropout=0.5),
    # Graph MIL (services/mil/GNN.py, train.py --model gnn): the same encoder (-> N x 64), then Patch-GCN on the
    # 8-neighbour tissue grid: Linear(64, dim) + ReLU, `layers` GENConv layers (softmax aggregation with a learned
    # temperature, residual + LayerNorm from the second on), every depth concatenated, non-gated attention
    # pooling -> 1 logit. Training, ClusterGCN-style: train_patches connected patches per slide and read (also
    # the per-epoch VAL_PATCHES view is connected); final evaluation on whole slides.
    gnn=dict(in_dim=42, dim=128, layers=3, dropout=0.25, layer_dropout=0.1, patch_size=PATCH_SIZE, train_patches=8000),
    # Inputs are always standardised per channel with the training slides' mean and std (saved in the checkpoint).
)
# As in IPD-Brain's Main_DTFD_MIL.py: Adam, lr x lr_decay at epoch lr_step; the checkpoint is the epoch with the
# best val AUC; training stops after patience epochs without a better one, but not
# before min_epochs. epochs 50 is a cap (was 200). patience / min_epochs 10 (IPD-Brain: 20 / 85): on the
# GigaPath-flash runs the folds' shared p53 gradient direction was used up by epoch ~3 and val loss rose from
# epoch ~5 (later epochs only fit the training patients), and an epoch costs hours on the NAS (~11.7 MB/s).
# slides_per_step: slide visits whose gradients are averaged per optimizer step (1 = IPD-Brain, one step per
# slide). 64, with lr 2e-4, as on the GigaPath-flash DTFD runs: per-slide p53 gradients only share a direction
# when ~60 slides are averaged (services/pipeline.BioMarkerPredictor.train_slide).
TRAIN = dict(epochs=50, lr=2e-4, weight_decay=1e-4, lr_step=90, lr_decay=0.2, patience=10, min_epochs=10,
             slides_per_step=64)
# Reading less from the NAS (~11.7 MB/s, ~21 KB per patch, a full slide ~2 GB, ~3 min):
# VAL_PATCHES: the per-epoch validation (checkpoint choice, early stopping) scores each val slide on the same
# fixed VAL_PATCHES patches every epoch (~170 MB) instead of all of them; the threshold and the val / test
# metrics and ROIs then use full slides, once. (On GigaPath-flash, fold-0 checkpoint: 8000 random patches vs
# all, Spearman 0.999 between the slide probabilities, val AUC 0.641 vs 0.643.) 0 = all patches every epoch.
VAL_PATCHES = 8000
# STATS_PATCHES: random patches per training slide for the standardisation mean / std (42 channels; ~300k
# patches x 256 cells is ample), instead of a train_patches draw.
STATS_PATCHES = 1000
# Training reads (services/stage.py): a fetch thread stages the views from the NAS into STAGE_DIR (local storage)
# ahead of the GPU, a clean thread deletes them after use; at most STAGE_GB there. The fixed VAL_PATCHES views
# (the same bytes every epoch, ~170 MB each, ~83 GB for all 482 slides) stay staged as far as STAGE_GB allows, so
# a larger local disk reads less per epoch. /dev/shm is RAM (31 GiB on the server).
STAGE_DIR = "/dev/shm/gigatime-stage"
STAGE_GB = 24

# DTFD-ResNet50

## Folder structure
```
compute_embeddings.py  ResNet-50 patch embeddings (2048-d) from the patch folders
config.py              data paths (NAS address from .env)
dataset.py             slides + labels, stratified 80/20 train/val split (saved to splits/split_info.csv)
model.py               DTFD-MIL model
pipeline.py            training, evaluation, metrics
visualisation.py       QuPath ROIs from the attention
main.py                entry point: train, then evaluate the best checkpoint
env.py                 reads NAS addresses / credentials from .env (format: .env.example)
models/                bt_rn50_ep200.torch (ResNet-50, Barlow Twins pathology weights)
```

## Algorithm
ResNet-50 (Barlow Twins, pathology-pretrained) patch features (2048-d) → DTFD-MIL: each slide split into 5 random
pseudo-bags, tier-1 attention MIL per pseudo-bag, attention-feature distillation, tier-2 attention MIL over the
pseudo-bag features → slide label. Hidden dim 512, lr 1e-4, weight decay 1e-3, 40 epochs, gradient accumulation
over 8 slides.

## How to run
Install the root `requirements.txt`; copy `.env.example` to `.env` and fill it in; ResNet-50 weights in
`../models/` (see the root README Setup). `main.py` expects `../resnet50_embeddings/` and
`../ground_truth.csv`.
```bash
python compute_embeddings.py
python main.py
```

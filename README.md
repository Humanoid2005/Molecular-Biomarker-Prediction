# H&E Slide-Level Biomarker Prediction (IPD-Brain glioma)

## Problem statement
Predict the immunohistochemistry biomarkers **p53** (main focus), **IDH1R132H** and **ATRX** of a glioma directly from
its H&E whole-slide image, without IHC staining. The data is the IPD-Brain dataset (482 slides, ~360 patients; p53 ~38%
positive), with slide-level labels only, so every method is multiple-instance learning (MIL) over the slide's 256 px
tissue patches. Each model also exports QuPath ROIs (GeoJSON) of the regions driving its prediction. Evaluation follows
the IPD-Brain paper (arXiv 2402.15832): 10-fold cross-validation, patient-wise 80/10/10 splits, slide-level AUC.

## Algorithms tried
| Algorithm | Type | Folder |
|---|---|---|
| DTFD-MIL | MIL (pseudo-bags, two-tier attention) | DTFD-ResNet50, Gigapath-Flash, GigaTIME-Flash |
| ABMIL | MIL (attention pooling) | Gigapath-Flash |
| CLAM-SB | MIL (attention + instance clustering) | Gigapath-Flash |
| Patch-GCN | graph MIL (GENConv on the patch grid) | Gigapath-Flash-GNN, GigaTIME-Flash |
| Phenotype region graph | graph MIL (k-means phenotype regions, typed edges) | Gigapath-Flash-GNN |
| PhenoGPR | graph MIL (GPR-GNN filter + pooling within GigaTIME protein groups) | PhenoGPR |

## Embeddings tried
All frozen (not fine-tuned), one vector or map per patch:
- **ResNet-50** (Barlow Twins, pathology-pretrained), 2048-d
- **GigaPath-flash**, 384-d
- **Phikon-v2**, 1024-d
- **GigaTIME-flash**, `[16, 16, 42]` virtual-protein maps (mean and max of 21 predicted protein channels per cell); its
  per-patch [N, 42] summary also defines PhenoGPR's protein groups

## Setup
1. Python 3.10+ with a CUDA GPU for training and embedding. Install the dependencies of the folder you use:
   `pip install -r <folder>/requirements.txt` (or the root `requirements.txt`).
2. NAS access: in each folder that has a `.env.example`, copy it to `.env` and fill in the NAS addresses, shares,
   users and passwords. `.env` is git-ignored; never commit it. Folders without `.env.example` do not use the NAS.
3. Model weights (git-ignored, download them yourself):
   - GigaPath-flash: [prov-gigapath/prov-gigapath-flash](https://huggingface.co/prov-gigapath/prov-gigapath-flash)
     (gated: accept the licence, then `huggingface-cli login`) -> `Gigapath-Pipeline/models/gigapath-flash/`
     (`tile_encoder.bin`, `slide_encoder.pth`, `config.json`).
   - GigaTIME-flash: [prov-gigatime/gigatime-flash](https://huggingface.co/prov-gigatime/gigatime-flash) (gated)
     -> `Gigapath-Pipeline/models/gigatime-flash.pth`.
   - Phikon-v2: [owkin/phikon-v2](https://huggingface.co/owkin/phikon-v2), downloaded automatically on first use.
   - ResNet-50 (Barlow Twins): `bt_rn50_ep200.torch` from
     [lunit-io/benchmark-ssl-pathology](https://github.com/lunit-io/benchmark-ssl-pathology/releases) -> `models/`
     one level above the folder you run from (`../models/bt_rn50_ep200.torch`).
4. Paths: `config.py` (`EMBEDDINGS_PATH`, `GIGATIME_PATH`, `GT_CSV_PATH`) and the embedders' output folders point to
   the training server; change them to your copies. `ground_truth.csv` (slide labels) is included.
5. Order: `preprocessing` (patches) -> an embedder (`Gigapath-Pipeline` or a codebase's `utils/`) -> a training
   folder (`train.py`), then `evaluate.py`. `PhenoGPR-Codebase` also needs the GigaTIME per-patch summary from
   `GigaTIME-Flash-Codebase/utils/gigatime-channel-summary.py`.

## Folders
- [preprocessing](preprocessing/README.md): tissue patch extraction from the raw slides, NAS utilities
- [Gigapath-Pipeline](Gigapath-Pipeline/README.md): GigaPath-flash / GigaTIME-flash embedders, first slide-encoder model
- [DTFD-ResNet50](DTFD-ResNet50/README.md): first pipeline, DTFD-MIL on ResNet-50 features
- [Gigapath-Flash-Codebase](Gigapath-Flash-Codebase/README.md): DTFD, ABMIL, CLAM on GigaPath-flash
- [Gigapath-Flash-GNN-Codebase](Gigapath-Flash-GNN-Codebase/README.md): Patch-GCN and the phenotype region graph; embedders
- [GigaTIME-Flash-Codebase](GigaTIME-Flash-Codebase/README.md): DTFD and Patch-GCN on GigaTIME-flash maps read from the NAS
- [PhenoGPR-Codebase](PhenoGPR-Codebase/README.md): PhenoGPR on Phikon-v2 + GigaTIME protein groups

# Gigapath-Pipeline

## Folder structure
```
gigapath-flash-embedder.py  patches (.h5, EHRC NAS) -> GigaPath-flash 384-d embedding per patch, one .pth per slide
gigatime-flash-embedder.py  patches -> GigaTIME-flash [16, 16, 42] map per patch, written to the EHRC NAS
main.py                     trains the slide-encoder classifier below
config.py, dataset.py, model.py, pipeline.py, visualisation.py
gigapath/                   GigaPath tile / slide encoder code (LongNet)
GigaTIME/                   GigaTIME-flash model code
models/                     weights (git-ignored): gigapath-flash/{tile_encoder.bin, slide_encoder.pth, config.json},
                            gigatime-flash.pth
env.py                      reads the NAS settings from .env
```

## Algorithm
The first GigaPath pipeline: the GigaPath-flash LongNet slide encoder (`gigapath_slide_enc12l384d`) on the patch
embeddings and their coordinates, frozen except its last 2 layers and final norm, followed by a Linear(384, 1)
head trained with BCE. The embedders here also produced the GigaPath-flash and GigaTIME-flash embeddings used by
the other folders.

## How to run
Copy `.env.example` to `.env` and fill it in. Put the weights in `models/` (see the root README) and set the paths
at the top of `config.py`, `main.py` and each embedder's `__main__` block.
```bash
python gigapath-flash-embedder.py
python gigatime-flash-embedder.py
python main.py
```

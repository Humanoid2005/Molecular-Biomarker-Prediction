# preprocessing

## Folder structure
```
extract_patches.py         raw slides (PROF NAS) -> 256 px tissue patches, one .h5 per slide (EHRC NAS)
convert_to_h5.py           older PNG-folder patches -> .h5 (PROF NAS -> EHRC NAS)
h5_reader.py               PatchesReader: reads patches from a slide's .h5
test_remote_reader.py      reads one .h5 from the EHRC NAS (connection check)
push_embeddings_to_nas.py  uploads local embedding .pth files to the EHRC NAS
check_nas.py, check_free_space.py, copy_to_nas.py   NAS utilities (folder sizes, free space, copy)
config.py                  local paths of the first (ResNet-50) pipeline
env.py                     reads the NAS settings from .env
```

## Algorithm
Per slide: a tissue mask from a 32x-downsampled thumbnail (Otsu threshold on HSV saturation, morphological close +
open); the slide is tiled into 256 x 256 px patches at full resolution and a patch is kept if at least 50% of it is
tissue. Patches are PNG-encoded and packed into one HDF5 file per slide (`image_bytes`, `offsets`, `lengths`,
`filenames`, named `<x>_<y>.png`).

## How to run
Copy `.env.example` to `.env` and fill in both NAS (PROF: raw slides; EHRC: patches and embeddings). Needs
`openslide`, `opencv-python`, `h5py`, `smbprotocol`.
```bash
python extract_patches.py --workers 16
python test_remote_reader.py
```

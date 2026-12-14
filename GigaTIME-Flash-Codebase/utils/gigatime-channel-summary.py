"""Per-patch GigaTIME-flash protein summary, computed once per slide (user's exception to the no-cache rule).

Each GigaTIME-flash slide (~2 GB on the EHRC NAS) holds per patch a [16, 16, 42] map: per 16 px cell the mean
(channels 0-20) and the max (channels 21-41) of 21 predicted proteins. Per patch this keeps 42 numbers:

    summary[:, :21] = mean over the 256 cells of channels 0-20     (mean version)
    summary[:, 21:] = max  over the 256 cells of channels 21-41    (max version)

and saves {"embeddings": [N, 42] float16, "patch_names", "channel_names", "protein_names"} per slide (~8 MB), the
same layout as the source files. Every patch and cell is used; nothing is learned or fold-specific.

Run from the GigaTIME-Flash-Codebase folder (config.EMBEDDINGS_PATH = the NAS mount):
    python utils/gigatime-channel-summary.py
Finished slides are skipped, so an interrupted run resumes; each file is written under a temporary name and
renamed when complete, so an interruption never leaves a truncated .pth.
"""
import argparse
import os
import sys
import zipfile
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.nas_fs_adaptor import PthFile, listdir, open_file

PROTEINS = 21
CHUNK = 4096  # patches per read: one contiguous ~88 MB read


def summarise(path):
    """-> dict for torch.save: [N, 42] float16 summary + the source's names."""
    with PthFile(path) as pth:
        data = pth.data
        maps = data["embeddings"]  # LazyTensor [N, 16, 16, 42]
        n = len(maps)
        summary = torch.empty(n, 2 * PROTEINS, dtype=torch.float16)
        for start in range(0, n, CHUNK):
            x = maps.rows(range(start, min(start + CHUNK, n))).float()
            summary[start:start + len(x), :PROTEINS] = x[..., :PROTEINS].mean(dim=(1, 2)).half()
            summary[start:start + len(x), PROTEINS:] = x[..., PROTEINS:].amax(dim=(1, 2)).half()
        out = {"embeddings": summary, "patch_names": data["patch_names"]}
        for key in ("channel_names", "protein_names"):
            if key in data:
                out[key] = data[key]
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default=config.EMBEDDINGS_PATH)
    parser.add_argument("--out", default="/home/pathousr4/sriram-srikanth/gigapath-channel-weights")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    slides = sorted(f for f in listdir(args.embeddings) if f.endswith(".pth"))
    todo = [f for f in slides if not os.path.exists(os.path.join(args.out, f))]
    print(f"{len(slides)} slides, {len(slides) - len(todo)} already done, {len(todo)} to go -> {args.out}")
    failed = []
    for name in tqdm(todo, desc="Slides"):
        source = args.embeddings.rstrip("/") + "/" + name
        target = os.path.join(args.out, name)
        try:
            with open_file(source) as f:
                if not zipfile.is_zipfile(f):
                    raise ValueError("not a zip file (corrupted .pth)")
            out = summarise(source)
        except Exception as error:
            print(f"Skipping {name}: {error}")
            failed.append(name)
            continue
        torch.save(out, target + ".part")
        os.replace(target + ".part", target)
    if failed:
        print(f"{len(failed)} slide(s) failed: {failed}")


if __name__ == "__main__":
    main()

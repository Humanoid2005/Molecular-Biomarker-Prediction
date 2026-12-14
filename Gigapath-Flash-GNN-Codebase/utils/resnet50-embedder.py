"""ResNet-50 (Lunit Barlow Twins, bt_rn50_ep200; the IPD-Brain paper's encoder) patch embeddings of the IPD-Brain
slides, in the GigaPath-flash format.

Reads the patch .h5 files (made by extract_patches.py: 256 px tiles, >= 50% tissue) from the EHRC NAS mount,
embeds every patch with ResNet-50 (224 px resize + Lunit's pathology normalisation; global-average-pooled, 2048-d)
and writes one "<slide>.pth" = {"embeddings": float32 [N, 2048], "patch_names": ["x_y.png", ...]} per slide.
The .h5 is read in place on the mount (no local copy). Slides whose .pth already exists are skipped; each .pth is
written as .pth.part and then renamed.

Run (GPU server): python utils/resnet50-embedder.py [--weights ../models/bt_rn50_ep200.torch] [--batch-size 256]
                  [--workers 8]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset, default_collate
from tqdm import tqdm

cv2.setNumThreads(1)

PATCHES_DIR = "/home/pathousr4/sriram-srikanth/ehrc_nas_mount/patches"
OUTPUT_DIR = "/home/pathousr4/sriram-srikanth/ehrc_nas_mount/resnet50-embeddings"
WEIGHTS = "../models/bt_rn50_ep200.torch"
# Mean / std of Lunit's pretraining data (github.com/lunit-io/benchmark-ssl-pathology), not ImageNet's.
MEAN, STD = [0.70322989, 0.53606487, 0.66096631], [0.21716536, 0.26081574, 0.20723464]
# Above this fraction of undecodable patches the slide is skipped instead of saved.
MAX_CORRUPT_FRACTION = 0.01


class SlidePatchDataset(Dataset):
    """Patches of one slide's .h5 (image_bytes + offsets / lengths / filenames), decoded on the fly."""
    def __init__(self, h5_path, transform):
        self.h5_path, self.transform = h5_path, transform
        self.file = None
        with h5py.File(h5_path, "r") as f:
            self.offsets = f["offsets"][:]
            self.lengths = f["lengths"][:]
            self.filenames = f["filenames"][:]

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self.file is None:
            # image_bytes is chunked in 4 MB; a larger chunk cache keeps consecutive patches from re-reading a chunk.
            self.file = h5py.File(self.h5_path, "r", rdcc_nbytes=64 * 1024 * 1024)
            self.image_bytes = self.file["image_bytes"]
        offset, length = self.offsets[index], self.lengths[index]
        raw = np.frombuffer(self.image_bytes[offset : offset + length], dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if len(raw) > 0 else None
        if img is None:
            return None  # truncated or corrupt PNG; dropped by skip_corrupt_collate
        pixels = self.transform(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        name = self.filenames[index]
        return pixels, name.decode("utf-8") if isinstance(name, bytes) else name


def skip_corrupt_collate(batch):
    batch = [item for item in batch if item is not None]
    return default_collate(batch) if batch else None


def load_resnet50(weights_path, device):
    """torchvision ResNet-50 with the Barlow Twins trunk weights; fc removed, so the output is the 2048-d pool."""
    model = models.resnet50(weights=None)
    model.fc = nn.Identity()
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()})
    return model.to(device).eval()


def main(weights, batch_size, num_workers):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    print(f"Device: {device}, autocast: {dtype if device.type == 'cuda' else 'off'}")
    model = load_resnet50(weights, device)
    transform = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    slides = sorted(f for f in os.listdir(PATCHES_DIR) if f.endswith(".h5"))
    done = {os.path.splitext(f)[0] for f in os.listdir(OUTPUT_DIR) if f.endswith(".pth")}
    todo = [f for f in slides if os.path.splitext(f)[0] not in done]
    print(f"{len(slides)} slides, {len(slides) - len(todo)} already embedded, {len(todo)} to do")
    damaged = []

    for filename in tqdm(todo, desc="Slides", dynamic_ncols=True):
        slide_name = os.path.splitext(filename)[0]
        out_path = os.path.join(OUTPUT_DIR, f"{slide_name}.pth")
        if os.path.exists(out_path):  # written by another run meanwhile
            continue
        try:
            dataset = SlidePatchDataset(os.path.join(PATCHES_DIR, filename), transform)
        except Exception as e:
            print(f"\n[!] {filename}: unreadable .h5 ({e})")
            damaged.append(slide_name)
            continue
        if len(dataset) == 0:
            print(f"\n[!] {filename}: no patches")
            continue

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=device.type == "cuda", collate_fn=skip_corrupt_collate)
        embeddings, patch_names = [], []
        with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            for batch in tqdm(loader, desc=f"Embed {slide_name}", leave=False):
                if batch is None:
                    continue
                pixels, names = batch
                embeddings.append(model(pixels.to(device, non_blocking=True)).float().cpu())
                patch_names.extend(names)

        num_corrupt = len(dataset) - len(patch_names)
        if num_corrupt > MAX_CORRUPT_FRACTION * len(dataset):
            # Not saved, so the next run retries it; re-extract the slide if it keeps failing.
            print(f"\n[!] {slide_name}: {num_corrupt}/{len(dataset)} undecodable patches, not saved")
            damaged.append(slide_name)
            continue
        if num_corrupt:
            print(f"\n{slide_name}: skipped {num_corrupt}/{len(dataset)} undecodable patches")

        part = out_path + ".part"
        torch.save({"embeddings": torch.cat(embeddings), "patch_names": patch_names}, part)
        os.replace(part, out_path)

    if damaged:
        print(f"Slides not saved (re-extract these): {', '.join(damaged)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ResNet-50 (Barlow Twins) patch embeddings from the patch .h5 files")
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.weights, args.batch_size, args.workers)

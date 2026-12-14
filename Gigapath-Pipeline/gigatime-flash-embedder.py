import os
import sys
import time
import tempfile
from pathlib import Path

import h5py
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import smbclient

# Add GigaTIME/scripts to path and import GigaTIME-Flash model
GIGATIME_SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GigaTIME", "scripts")
if GIGATIME_SCRIPTS not in sys.path:
    sys.path.insert(0, GIGATIME_SCRIPTS)

from archs import load_flash, KEEP_CHANNEL_INDICES, PROTEIN_CHANNEL_NAMES


class SlidePatchDataset(Dataset):
    """Custom Dataset to load patches for a single slide from an HDF5 file."""
    def __init__(self, h5_path, transform=None):
        self.h5_path = h5_path
        self.transform = transform
        self.file = None

        with h5py.File(self.h5_path, 'r') as f:
            self.offsets = f['offsets'][:]
            self.lengths = f['lengths'][:]
            self.filenames = f['filenames'][:]
            self.num_patches = len(self.offsets)

    def __len__(self):
        return self.num_patches

    def __getitem__(self, index):
        if self.file is None:
            self.file = h5py.File(self.h5_path, 'r')
            self.image_bytes = self.file['image_bytes']

        offset = self.offsets[index]
        length = self.lengths[index]
        raw_bytes = self.image_bytes[offset : offset + length]

        img_array = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(img)
        if self.transform:
            image = self.transform(image)

        fname = self.filenames[index]
        if isinstance(fname, bytes):
            fname = fname.decode('utf-8')

        return image, fname


def generate_embeddings(BASE_DIR_PATH, NAS_OUTPUT_DIR_PATH, weights_path, batch_size=32, num_workers=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on device: {device}")

    try:
        smbclient.makedirs(NAS_OUTPUT_DIR_PATH, exist_ok=True)
    except Exception:
        pass

    model = load_flash(weights_path, device=device)

    # GigaTIME-Flash expects 256x256 inputs with ImageNet normalization
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print(f"Monitoring {BASE_DIR_PATH} for new .h5 slides via smbclient...")
    TOTAL_EXPECTED_SLIDES = 484

    # Check already processed slides directly on the NAS (.h5 files)
    try:
        entries = smbclient.scandir(NAS_OUTPUT_DIR_PATH)
        processed_slides = {os.path.splitext(e.name)[0] for e in entries if e.is_file() and e.name.endswith(".h5")}
    except Exception as e:
        print(f"Notice: Could not list NAS output folder: {e}")
        processed_slides = set()

    overall_pbar = tqdm(desc="Total Slides Embedded", total=TOTAL_EXPECTED_SLIDES, initial=len(processed_slides), dynamic_ncols=True)

    while True:
        if len(processed_slides) >= TOTAL_EXPECTED_SLIDES:
            print(f"\nAll {TOTAL_EXPECTED_SLIDES} expected slides have been processed. Exiting monitor.")
            break

        try:
            entries = smbclient.scandir(BASE_DIR_PATH)
            slide_files = [e.name for e in entries if e.is_file() and e.name.endswith(".h5")]
        except Exception as e:
            print(f"Failed to list input directory via smbclient: {e}")
            time.sleep(15)
            continue

        slide_files.sort()

        found_new = False
        found_incomplete = False
        for slide_file in slide_files:
            slide_name = os.path.splitext(slide_file)[0]
            if slide_name in processed_slides:
                continue

            remote_output_path = rf"{NAS_OUTPUT_DIR_PATH}\{slide_name}.h5"
            try:
                smbclient.stat(remote_output_path)
                processed_slides.add(slide_name)
                overall_pbar.update(1)
                continue
            except Exception:
                pass

            remote_h5_path = rf"{BASE_DIR_PATH}\{slide_file}"

            with tempfile.TemporaryDirectory() as temp_dir:
                local_h5 = os.path.join(temp_dir, slide_file)
                print(f"\nDownloading {slide_file} from NAS...")
                try:
                    file_size = smbclient.stat(remote_h5_path).st_size
                    with smbclient.open_file(remote_h5_path, mode="rb") as f_src:
                        with open(local_h5, "wb") as f_dst:
                            with tqdm(total=file_size, unit="B", unit_scale=True, desc=f"DL {slide_file}", leave=False) as pbar:
                                while chunk := f_src.read(4 * 1024 * 1024):
                                    f_dst.write(chunk)
                                    pbar.update(len(chunk))
                except Exception as e:
                    print(f"\nWarning: Could not download {slide_file} (might be currently uploading): {e}")
                    found_incomplete = True
                    continue

                try:
                    with h5py.File(local_h5, 'r') as f:
                        pass
                except Exception as e:
                    print(f"\nWarning: {slide_file} is an incomplete HDF5 file (still uploading?). Skipping for now.")
                    found_incomplete = True
                    continue

                found_new = True
                dataset = SlidePatchDataset(local_h5, transform=transform)
                total_patches = len(dataset)
                if total_patches == 0:
                    print(f"\nWarning: No patches found in {slide_file}")
                    processed_slides.add(slide_name)
                    overall_pbar.update(1)
                    continue

                dataloader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=True
                )

                temp_h5 = os.path.join(temp_dir, f"{slide_name}.h5")
                write_idx = 0
                all_filenames = []

                # Iteratively stream each batch directly into local HDF5 on disk
                with h5py.File(temp_h5, "w") as h5_out:
                    embeddings_ds = h5_out.create_dataset(
                        "embeddings",
                        shape=(total_patches, 256, 256, 21),
                        maxshape=(None, 256, 256, 21),
                        dtype=np.float16,
                        chunks=(1, 256, 256, 21)
                    )
                    h5_out.create_dataset(
                        "channel_names",
                        data=np.array(PROTEIN_CHANNEL_NAMES, dtype=h5py.string_dtype(encoding="utf-8"))
                    )

                    with torch.no_grad():
                        for images, filenames in tqdm(dataloader, desc=f"Embedding {slide_name}", leave=False):
                            images = images.to(device, non_blocking=True)
                            preds = model(images)  # Raw output: [B, 23, 256, 256]
                            preds_21 = preds[:, KEEP_CHANNEL_INDICES, :, :]  # 21 protein channels: [B, 21, 256, 256]
                            preds_21 = torch.sigmoid(preds_21)  # 1. Apply sigmoid activation
                            preds_21 = preds_21.permute(0, 2, 3, 1).contiguous()  # [B, 256, 256, 21]

                            # 2. Downcast to float16 numpy array
                            batch_preds = preds_21.half().cpu().numpy()

                            # 3. Chunked disk writing: write directly to HDF5 dataset
                            current_bs = batch_preds.shape[0]
                            embeddings_ds[write_idx : write_idx + current_bs] = batch_preds
                            write_idx += current_bs
                            all_filenames.extend(filenames)

                    if write_idx != total_patches:
                        embeddings_ds.resize((write_idx, 256, 256, 21))

                    h5_out.create_dataset(
                        "patch_names",
                        data=np.array(all_filenames, dtype=h5py.string_dtype(encoding="utf-8")),
                        compression="gzip",
                        compression_opts=4
                    )

                if write_idx > 0:
                    file_size = os.path.getsize(temp_h5)
                    print(f"Directly pushing {slide_name}.h5 ({write_idx} patches, {file_size / (1024**3):.2f} GB) to NAS...")
                    with open(temp_h5, "rb") as f_src, smbclient.open_file(remote_output_path, mode="wb") as f_dst:
                        with tqdm(total=file_size, unit="B", unit_scale=True, desc=f"Push {slide_name}.h5", leave=False) as pbar:
                            while chunk := f_src.read(4 * 1024 * 1024):
                                f_dst.write(chunk)
                                pbar.update(len(chunk))
                    print(f"Successfully pushed {slide_name}.h5 to NAS.")
                else:
                    print(f"\nWarning: No patches generated for {slide_name}")

                processed_slides.add(slide_name)
                overall_pbar.update(1)

        if not found_new:
            if found_incomplete:
                print("\nSlide is still being processed/uploaded. Waiting 10 minutes before checking again...")
                time.sleep(600)
            else:
                time.sleep(600)


if __name__ == "__main__":
    from env import nas
    OUT_NAS_IP, OUT_SHARE, OUT_USER, OUT_PASS = nas("EHRC")

    smbclient.ClientConfig(session_timeout=36000)
    smbclient.register_session(OUT_NAS_IP, username=OUT_USER, password=OUT_PASS)

    BASE_OUT_SMB = rf"\\{OUT_NAS_IP}\{OUT_SHARE}\sriram-srikanth\patches"
    PATCHES_PATH = BASE_OUT_SMB
    base_folder = PATCHES_PATH
    MODEL_PATH = "/home/pathousr4/sriram-srikanth/Histopathological-Biomarker-Predictions/Gigapath-Pipeline/models"
    nas_output_folder = rf"\\{OUT_NAS_IP}\{OUT_SHARE}\sriram-srikanth\gigatime-flash-embeddings"

    weights_path = os.path.join(MODEL_PATH, "gigatime-flash.pth")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gigatime-flash.pth")

    generate_embeddings(
        BASE_DIR_PATH=base_folder,
        NAS_OUTPUT_DIR_PATH=nas_output_folder,
        weights_path=weights_path,
        batch_size=32,
        num_workers=4
    )
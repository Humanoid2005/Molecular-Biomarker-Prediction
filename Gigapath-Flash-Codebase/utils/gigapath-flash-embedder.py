import os
import glob
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import sys
import timm
import torch.nn as nn
from timm.layers import SwiGLUPacked
import smbclient
import tempfile
import h5py
import cv2
import numpy as np

completed_slides = [
    "IN Brain-0002.tiff", "IN Brain-0004(a).tiff", "IN Brain-0004(b).tiff", "IN Brain-0007(a).tiff",
    "IN Brain-0007(b).tiff", "IN Brain-0008(a).tiff", "IN Brain-0008(b).tiff", "IN Brain-0012(a).tiff",
    "IN Brain-0012(b).tiff", "IN Brain-0013(a).tiff", "IN Brain-0013(b).tiff", "IN Brain-0015(a).tiff",
    "IN Brain-0015(b).tiff", "IN Brain-0020.tiff", "IN Brain-0021.tiff", "IN Brain-0024.tiff",
    "IN Brain-0025(a).tiff", "IN Brain-0025(b).tiff", "IN Brain-0029(a).tiff", "IN Brain-0029(b).tiff",
    "IN Brain-0029(c).tiff", "IN Brain-0030.tiff", "IN Brain-0031(a).tiff", "IN Brain-0031(b).tiff",
    "IN Brain-0031(c).tiff", "IN Brain-0031(d).tiff", "IN Brain-0034.tiff", "IN Brain-0035(a).tiff",
    "IN Brain-0035(b).tiff", "IN Brain-0036(a).tiff", "IN Brain-0036(b).tiff", "IN Brain-0038.tiff",
    "IN Brain-0039.tiff", "IN Brain-0040(a).tiff", "IN Brain-0040(b).tiff", "IN Brain-0041(a).tiff",
    "IN Brain-0041(b).tiff", "IN Brain-0042.tiff", "IN Brain-0044(a).tiff", "IN Brain-0044(b).tiff",
    "IN Brain-0045.tiff", "IN Brain-0046.tiff", "IN Brain-0047.tiff", "IN Brain-0048.tiff",
    "IN Brain-0050(a).tiff", "IN Brain-0050(b).tiff", "IN Brain-0052(a).tiff", "IN Brain-0052(b).tiff",
    "IN Brain-0052(c).tiff", "IN Brain-0056.tiff", "IN Brain-0057.tiff", "IN Brain-0058(a).tiff",
    "IN Brain-0058(b).tiff", "IN Brain-0059(a).tiff", "IN Brain-0059(b).tiff", "IN Brain-0059(c).tiff",
    "IN Brain-0060.tiff", "IN Brain-0061(a).tiff", "IN Brain-0061(b).tiff", "IN Brain-0062(a).tiff",
    "IN Brain-0062(b).tiff", "IN Brain-0063(a).tiff", "IN Brain-0063(b).tiff", "IN Brain-0063(c).tiff",
    "IN Brain-0064(a).tiff", "IN Brain-0064(b).tiff", "IN Brain-0065.tiff", "IN Brain-0066.tiff",
    "IN Brain-0067.tiff", "IN Brain-0068(a).tiff", "IN Brain-0068(b).tiff", "IN Brain-0069(a).tiff",
    "IN Brain-0069(b).tiff", "IN Brain-0070(a).tiff", "IN Brain-0070(b).tiff", "IN Brain-0071(a).tiff",
    "IN Brain-0071(c).tiff", "IN Brain-0072(a).tiff", "IN Brain-0072(b).tiff", "IN Brain-0072(c).tiff",
    "IN Brain-0072(d).tiff", "IN Brain-0073(a).tiff", "IN Brain-0073(b).tiff", "IN Brain-0074.tiff",
    "IN Brain-0075.tiff", "IN Brain-0076.tiff", "IN Brain-0077(a).tiff", "IN Brain-0077(b).tiff",
    "IN Brain-0077(c).tiff", "IN Brain-0078.tiff", "IN Brain-0079(a).tiff", "IN Brain-0079(b).tiff",
    "IN Brain-0080(a).tiff", "IN Brain-0080(b).tiff", "IN Brain-0081(a).tiff", "IN Brain-0081(b).tiff",
    "IN Brain-0082.tiff", "IN Brain-0083.tiff", "IN Brain-0084.tiff", "IN Brain-0085(a).tiff",
    "IN Brain-0085(b).tiff", "IN Brain-0085(c).tiff", "IN Brain-0085(d).tiff", "IN Brain-0086(a).tiff",
    "IN Brain-0086(b).tiff", "IN Brain-0086(c).tiff", "IN Brain-0088(a).tiff", "IN Brain-0088(b).tiff",
    "IN Brain-0089(a).tiff", "IN Brain-0089(b).tiff", "IN Brain-0090(a).tiff", "IN Brain-0090(b).tiff",
    "IN Brain-0091.tiff", "IN Brain-0092(a).tiff", "IN Brain-0092(b).tiff", "IN Brain-0093.tiff",
    "IN Brain-0094(a).tiff", "IN Brain-0094(b).tiff", "IN Brain-0094(c).tiff", "IN Brain-0094(d).tiff",
    "IN Brain-0094(e).tiff", "IN Brain-0094(f).tiff", "IN Brain-0094(g).tiff", "IN Brain-0094(i).tiff",
    "IN Brain-0094(j).tiff", "IN Brain-0095(a).tiff", "IN Brain-0095(b).tiff", "IN Brain-0095(c).tiff",
    "IN Brain-0096(a).tiff", "IN Brain-0096(b).tiff", "IN Brain-0097.tiff", "IN Brain-0098(a).tiff",
    "IN Brain-0098(b).tiff", "IN Brain-0099.tiff", "IN Brain-0100.tiff", "IN Brain-0101.tiff",
    "IN Brain-0102(a).tiff", "IN Brain-0102(b).tiff", "IN Brain-0103.tiff", "IN Brain-0104(a).tiff",
    "IN Brain-0104(b).tiff", "IN Brain-0104(c).tiff", "IN Brain-0105(a).tiff", "IN Brain-0105(b).tiff",
    "IN Brain-0106.tiff", "IN Brain-0107.tiff", "IN Brain-0108(a).tiff", "IN Brain-0108(b).tiff",
    "IN Brain-0108(c).tiff", "IN Brain-0108(d).tiff", "IN Brain-0109(a).tiff", "IN Brain-0109(b).tiff",
    "IN Brain-0110(a).tiff", "IN Brain-0110(b).tiff", "IN Brain-0111.tiff", "IN Brain-0112(a).tiff",
    "IN Brain-0112(b).tiff", "IN Brain-0112(c).tiff", "IN Brain-0113.tiff", "IN Brain-0114(a).tiff",
    "IN Brain-0114(b).tiff", "IN Brain-0115.tiff", "IN Brain-0116(a).tiff", "IN Brain-0116(b).tiff",
    "IN Brain-0117.tiff", "IN Brain-0118(a).tiff", "IN Brain-0118(b).tiff", "IN Brain-0119.tiff",
    "IN Brain-0120.tiff", "IN Brain-0121.tiff", "IN Brain-0122.tiff", "IN Brain-0123.tiff",
    "IN Brain-0124.tiff", "IN Brain-0125.tiff", "IN Brain-0126.tiff", "IN Brain-0128.tiff",
    "IN Brain-0129.tiff", "IN Brain-0130.tiff", "IN Brain-0131.tiff", "IN Brain-0132.tiff",
    "IN Brain-0133.tiff", "IN Brain-0134.tiff", "IN Brain-0135.tiff", "IN Brain-0136.tiff",
    "IN Brain-0137.tiff", "IN Brain-0138.tiff", "IN Brain-0139.tiff", "IN Brain-0140.tiff",
    "IN Brain-0141.tiff", "IN Brain-0142.tiff", "IN Brain-0143.tiff", "IN Brain-0144.tiff",
    "IN Brain-0145.tiff", "IN Brain-0146.tiff", "IN Brain-0147.tiff", "IN Brain-0148.tiff",
    "IN Brain-0149.tiff", "IN Brain-0150.tiff", "IN Brain-0151.tiff", "IN Brain-0152.tiff",
    "IN Brain-0153.tiff", "IN Brain-0154.tiff", "IN Brain-0155(a).tiff", "IN Brain-0155(b).tiff",
    "IN Brain-0156(a).tiff", "IN Brain-0156(b).tiff", "IN Brain-0157.tiff", "IN Brain-0158(a).tiff",
    "IN Brain-0158(b).tiff", "IN Brain-0159.tiff", "IN Brain-0160(a).tiff", "IN Brain-0160(b).tiff",
    "IN Brain-0161(a).tiff", "IN Brain-0161(b).tiff", "IN Brain-0162.tiff", "IN Brain-0163(a).tiff",
    "IN Brain-0163(b).tiff", "IN Brain-0164.tiff", "IN Brain-0165.tiff", "IN Brain-0166.tiff",
    "IN Brain-0167.tiff", "IN Brain-0168(a).tiff", "IN Brain-0168(b).tiff", "IN Brain-0169.tiff",
    "IN Brain-0170.tiff", "IN Brain-0171(a).tiff", "IN Brain-0171(b).tiff", "IN Brain-0172.tiff",
    "IN Brain-0173(a).tiff", "IN Brain-0173(b).tiff", "IN Brain-0174.tiff", "IN Brain-0175.tiff",
    "IN Brain-0176(a).tiff", "IN Brain-0176(b).tiff", "IN Brain-0178.tiff", "IN Brain-0179(a).tiff",
    "IN Brain-0179(b).tiff", "IN Brain-0180(a).tiff", "IN Brain-0180(b).tiff", "IN Brain-0181(a).tiff",
    "IN Brain-0181(b).tiff", "IN Brain-0182(a).tiff", "IN Brain-0182(b).tiff", "IN Brain-0183(a).tiff",
    "IN Brain-0183(b).tiff", "IN Brain-0185(a).tiff", "IN Brain-0185(b).tiff", "IN Brain-0186(a).tiff",
    "IN Brain-0186(b).tiff", "IN Brain-0187(a).tiff", "IN Brain-0187(b).tiff", "IN Brain-0188.tiff",
    "IN Brain-0189.tiff", "IN Brain-0190.tiff", "IN Brain-0191(a).tiff", "IN Brain-0191(b).tiff",
    "IN Brain-0192(a).tiff", "IN Brain-0192(b).tiff", "IN Brain-0193(a).tiff", "IN Brain-0193(b).tiff",
    "IN Brain-0194(a).tiff", "IN Brain-0194(b).tiff", "IN Brain-0195.tiff", "IN Brain-0196(a).tiff",
    "IN Brain-0196(b).tiff", "IN Brain-0197(a).tiff", "IN Brain-0197(b).tiff", "IN Brain-0198.tiff",
    "IN Brain-0199.tiff", "IN Brain-0200.tiff", "IN Brain-0201.tiff", "IN Brain-0202(a).tiff",
    "IN Brain-0202(b).tiff", "IN Brain-0203.tiff", "IN Brain-0204.tiff", "IN Brain-0205.tiff",
    "IN Brain-0206.tiff", "IN Brain-0207.tiff", "IN Brain-0208.tiff", "IN Brain-0209(a).tiff",
    "IN Brain-0209(b).tiff", "IN Brain-0210.tiff", "IN Brain-0211.tiff", "IN Brain-0213.tiff",
    "IN Brain-0214.tiff", "IN Brain-0215.tiff", "IN Brain-0216(a).tiff", "IN Brain-0216(b).tiff",
    "IN Brain-0217(a).tiff", "IN Brain-0217(b).tiff", "IN Brain-0218(a).tiff", "IN Brain-0218(b).tiff",
    "IN Brain-0219.tiff", "IN Brain-0220.tiff", "IN Brain-0221.tiff", "IN Brain-0222.tiff",
    "IN Brain-0223.tiff", "IN Brain-0224.tiff", "IN Brain-0225.tiff", "IN Brain-0226.tiff",
    "IN Brain-0227.tiff", "IN Brain-0228(a).tiff", "IN Brain-0228(b).tiff", "IN Brain-0229.tiff",
    "IN Brain-0231.tiff", "IN Brain-0232(a).tiff", "IN Brain-0232(b).tiff", "IN Brain-0233(a).tiff",
    "IN Brain-0233(b).tiff", "IN Brain-0234(a).tiff", "IN Brain-0234(b).tiff", "IN Brain-0235(a).tiff",
    "IN Brain-0235(b).tiff", "IN Brain-0236(a).tiff", "IN Brain-0236(b).tiff", "IN Brain-0237(a).tiff",
    "IN Brain-0237(b).tiff", "IN Brain-0237(c).tiff", "IN Brain-0238(a).tiff", "IN Brain-0238(b).tiff",
    "IN Brain-0238(c).tiff", "IN Brain-0239(a).tiff", "IN Brain-0239(b).tiff", "IN Brain-0240(a).tiff",
    "IN Brain-0240(b).tiff", "IN Brain-0241.tiff", "IN Brain-0242(a).tiff", "IN Brain-0242(b).tiff",
    "IN Brain-0243.tiff", "IN Brain-0244.tiff", "IN Brain-0245.tiff", "IN Brain-0246.tiff",
    "IN Brain-0247.tiff", "IN Brain-0248.tiff", "IN Brain-0249.tiff", "IN Brain-0250.tiff",
    "IN Brain-0251.tiff", "IN Brain-0252(a).tiff", "IN Brain-0252(b).tiff", "IN Brain-0253(a).tiff",
    "IN Brain-0253(b).tiff", "IN Brain-0254.tiff", "IN Brain-0255(a).tiff", "IN Brain-0255(b).tiff",
    "IN Brain-0256(a).tiff", "IN Brain-0256(b).tiff", "IN Brain-0257.tiff", "IN Brain-0258(a).tiff",
    "IN Brain-0258(b).tiff", "IN Brain-0259(a).tiff", "IN Brain-0259(b).tiff", "IN Brain-0260(a).tiff",
    "IN Brain-0260(b).tiff", "IN Brain-0261(a).tiff", "IN Brain-0261(b).tiff", "IN Brain-0262(a).tiff",
    "IN Brain-0262(b).tiff", "IN Brain-0263(a).tiff", "IN Brain-0263(b).tiff", "IN Brain-0264.tiff",
    "IN Brain-0265(a).tiff", "IN Brain-0265(b).tiff", "IN Brain-0266.tiff", "IN Brain-0267.tiff",
    "IN Brain-0268.tiff", "IN Brain-0269.tiff", "IN Brain-0270.tiff", "IN Brain-0271(a).tiff",
    "IN Brain-0271(b).tiff", "IN Brain-0272.tiff", "IN Brain-0273.tiff", "IN Brain-0274.tiff",
    "IN Brain-0275.tiff", "IN Brain-0276.tiff", "IN Brain-0277.tiff", "IN Brain-0278.tiff",
    "IN Brain-0279.tiff", "IN Brain-0280.tiff", "IN Brain-0281.tiff", "IN Brain-0282.tiff",
    "IN Brain-0283.tiff", "IN Brain-0284(a).tiff", "IN Brain-0284(b).tiff", "IN Brain-0285.tiff",
    "IN Brain-0286.tiff", "IN Brain-0287.tiff", "IN Brain-0288.tiff", "IN Brain-0289.tiff",
    "IN Brain-0290(a).tiff", "IN Brain-0290(b).tiff", "IN Brain-0291.tiff", "IN Brain-0292.tiff",
    "IN Brain-0294.tiff", "IN Brain-0295.tiff", "IN Brain-0296(a).tiff", "IN Brain-0296(b).tiff",
    "IN Brain-0297(a).tiff", "IN Brain-0297(b).tiff", "IN Brain-0298(a).tiff", "IN Brain-0298(b).tiff",
    "IN Brain-0299(a).tiff", "IN Brain-0299(b).tiff", "IN Brain-0301.tiff"
]

class SlidePatchDataset(Dataset):
    """Custom Dataset to load patches for a single slide from an HDF5 file."""
    def __init__(self, h5_path, transform=None):
        self.h5_path = h5_path
        self.transform = transform
        self.file = None
        
        # Read metadata once
        with h5py.File(self.h5_path, 'r') as f:
            self.offsets = f['offsets'][:]
            self.lengths = f['lengths'][:]
            self.filenames = f['filenames'][:]
            self.num_patches = len(self.offsets)

    def __len__(self):
        return self.num_patches

    def __getitem__(self, index):
        if self.file is None:
            # Open file in this worker process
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
            
        return image, self.filenames[index].decode('utf-8')

def load_gigapath_flash(weights_path, device):
    """Loads the ViT-S model from a locally downloaded .bin file."""
    
    # Create the bare architecture (ViT-Small, patch size 16, 224 resolution)
    # num_classes=0 removes the classification head to output raw embeddings
    model = timm.create_model(
        "vit_small_patch16_224", 
        pretrained=False, 
        num_classes=0, 
        act_layer=nn.SiLU,
        mlp_layer=SwiGLUPacked,
        mlp_ratio=16/3,
        init_values=1e-5,
        checkpoint_path=weights_path
    )
    
    model.to(device)
    model.eval() 
    return model

def generate_embeddings(BASE_DIR_PATH, OUTPUT_DIR_PATH, weights_path, batch_size=256, num_workers=8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on device: {device}")
    
    os.makedirs(OUTPUT_DIR_PATH, exist_ok=True)
    
    model = load_gigapath_flash(weights_path, device)
    
    # GigaPath-Flash expects 224x224 inputs to produce the 384-dim embeddings
    transform = transforms.Compose([
        transforms.Resize((224,224)), 
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    import time
    print(f"Monitoring {BASE_DIR_PATH} for new .h5 slides via smbclient...")
    
    TOTAL_EXPECTED_SLIDES = 484
    # Strip extensions (.tiff, .h5, etc.) so names match slide_name exactly
    processed_slides = {os.path.splitext(s)[0] for s in completed_slides}

    # Also include any slides already embedded and saved locally in OUTPUT_DIR_PATH
    if os.path.exists(OUTPUT_DIR_PATH):
        for f in os.listdir(OUTPUT_DIR_PATH):
            if f.endswith(".pth"):
                processed_slides.add(os.path.splitext(f)[0])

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
                
            output_file_path = os.path.join(OUTPUT_DIR_PATH, f"{slide_name}.pth")
            if os.path.exists(output_file_path):
                processed_slides.add(slide_name)
                overall_pbar.update(1)
                continue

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
                    # Test if it's a valid complete HDF5 file
                    with h5py.File(local_h5, 'r') as f:
                        pass
                except Exception as e:
                    print(f"\nWarning: {slide_file} is an incomplete HDF5 file (still uploading?). Skipping for now.")
                    found_incomplete = True
                    continue
                
                found_new = True
                dataset = SlidePatchDataset(local_h5, transform=transform)
                
                dataloader = DataLoader(
                    dataset, 
                    batch_size=batch_size, 
                    shuffle=False, 
                    num_workers=num_workers,
                    pin_memory=True 
                )
                
                slide_embeddings = []
                slide_patch_names = []
                
                with torch.no_grad():
                    for images, filenames in tqdm(dataloader, desc=f"Embedding {slide_name}", leave=False):
                        images = images.to(device, non_blocking=True)
                        embeddings = model(images)
                        slide_embeddings.append(embeddings.cpu())
                        slide_patch_names.extend(filenames)
                
                if slide_embeddings:
                    slide_embeddings = torch.cat(slide_embeddings, dim=0)
                    torch.save({
                        "embeddings": slide_embeddings,
                        "patch_names": slide_patch_names
                    }, output_file_path)
                else:
                    print(f"\nWarning: No patches generated for {slide_name}")
                
                processed_slides.add(slide_name)
                overall_pbar.update(1)
        
        if not found_new:
            if found_incomplete:
                print("\nSlide is still being processed/uploaded. Waiting 10 minutes before checking again...")
                time.sleep(600)  # Wait 10 minutes for patch extraction & upload to complete
            else:
                # Normal polling interval when no new files are on NAS
                time.sleep(600)

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from utils.env import nas
    OUT_NAS_IP, OUT_SHARE, OUT_USER, OUT_PASS = nas("EHRC")  # from .env

    smbclient.ClientConfig(session_timeout=36000)
    smbclient.register_session(OUT_NAS_IP, username=OUT_USER, password=OUT_PASS)
    BASE_OUT_SMB = rf"\\{OUT_NAS_IP}\{OUT_SHARE}\sriram-srikanth\patches"

    PATCHES_PATH = BASE_OUT_SMB
    base_folder = PATCHES_PATH 
    EMBEDDINGS_PATH = "/home/pathousr4/sriram-srikanth/gigapath-flash-embeddings"
    MODEL_PATH = "/home/pathousr4/sriram-srikanth/Histopathological-Biomarker-Predictions/Gigapath-Pipeline/models/gigapath-flash"
    output_folder = EMBEDDINGS_PATH
    
    tile_encoder_path = os.path.join(MODEL_PATH, "tile_encoder.bin")
    generate_embeddings(
        BASE_DIR_PATH=base_folder,
        OUTPUT_DIR_PATH=output_folder,
        weights_path=tile_encoder_path,
        batch_size=256, 
        num_workers=4 
    )
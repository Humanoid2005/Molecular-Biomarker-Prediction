import os
import time
import smbclient
import torch
from tqdm import tqdm

TOTAL_EXPECTED_FILES = 484
POLL_INTERVAL = 15  # seconds between polling checks

def upload_embeddings(local_dir, remote_smb_dir):
    try:
        smbclient.makedirs(remote_smb_dir, exist_ok=True)
    except Exception:
        pass

    # Discover any .pth files already uploaded to the NAS
    try:
        uploaded_files = {e.name for e in smbclient.scandir(remote_smb_dir) if e.is_file() and e.name.endswith(".pth")}
    except Exception as e:
        print(f"Warning: Could not list NAS remote directory: {e}. Starting with empty set.")
        uploaded_files = set()

    print(f"Monitoring '{local_dir}' for .pth files to upload to NAS...")
    print(f"Already on NAS: {len(uploaded_files)}/{TOTAL_EXPECTED_FILES}")

    overall_pbar = tqdm(
        desc="Total Embeddings Uploaded",
        total=TOTAL_EXPECTED_FILES,
        initial=len(uploaded_files),
        dynamic_ncols=True
    )

    while len(uploaded_files) < TOTAL_EXPECTED_FILES:
        if not os.path.exists(local_dir):
            time.sleep(POLL_INTERVAL)
            continue

        local_files = sorted([f for f in os.listdir(local_dir) if f.endswith(".pth")])
        found_new = False

        for file_name in local_files:
            if file_name in uploaded_files:
                continue

            local_path = os.path.join(local_dir, file_name)

            # Verify the file is fully written and not currently being saved by torch
            try:
                torch.load(local_path, map_location="cpu", weights_only=False)
            except Exception:
                continue

            remote_path = rf"{remote_smb_dir}\{file_name}"
            found_new = True

            try:
                file_size = os.path.getsize(local_path)
                with open(local_path, "rb") as f_src, smbclient.open_file(remote_path, mode="wb") as f_dst:
                    with tqdm(total=file_size, unit="B", unit_scale=True, desc=f"Uploading {file_name}", leave=False) as pbar:
                        while chunk := f_src.read(4 * 1024 * 1024):  # 4MB chunks
                            f_dst.write(chunk)
                            pbar.update(len(chunk))

                uploaded_files.add(file_name)
                overall_pbar.update(1)

                if len(uploaded_files) >= TOTAL_EXPECTED_FILES:
                    break

            except Exception as e:
                print(f"\nWarning: Failed to upload {file_name} ({e}). Will retry on next check.")

        if not found_new and len(uploaded_files) < TOTAL_EXPECTED_FILES:
            time.sleep(POLL_INTERVAL)

    overall_pbar.close()
    print(f"\nAll {TOTAL_EXPECTED_FILES} embeddings have been processed and uploaded to NAS.")


if __name__ == "__main__":
    from env import nas
    OUT_NAS_IP, OUT_SHARE, OUT_USER, OUT_PASS = nas("EHRC")

    smbclient.ClientConfig(session_timeout=36000)
    smbclient.register_session(OUT_NAS_IP, username=OUT_USER, password=OUT_PASS)

    BASE_OUT_SMB = rf"\\{OUT_NAS_IP}\{OUT_SHARE}\sriram-srikanth\gigapath_flash_embeddings"
    EMBEDDINGS_PATH = "/home/pathousr4/sriram-srikanth/gigapath-flash-embeddings"

    upload_embeddings(EMBEDDINGS_PATH, BASE_OUT_SMB)
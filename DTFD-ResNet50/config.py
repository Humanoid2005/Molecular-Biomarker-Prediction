import os

from env import nas

# NAS address and share: PROF_NAS_IP / PROF_NAS_SHARE in .env (format: .env.example)
NAS_SERVER_IP, SHARE_NAME = nas("PROF")[:2]

# Run net use \\<PROF_NAS_IP> /user:<PROF_NAS_USER> * on Windows
# Run gio mount "smb://<PROF_NAS_IP>/<PROF_NAS_SHARE>" on Linux

BASE_DIR = rf"\\{NAS_SERVER_IP}\{SHARE_NAME}\sriram-srikanth"
# uid = os.getuid()
# GVFS_ROOT = f"/run/user/{uid}/gvfs/smb-share:server={NAS_SERVER_IP},share={SHARE_NAME}"
# BASE_DIR = os.path.join(GVFS_ROOT, "sriram-srikanth")
#RAW_WSI_SLIDES_PATH = os.path.join(BASE_DIR, "images")
#PATCHES_PATH = os.path.join(BASE_DIR, "patches")
# EMBEDDINGS_PATH = os.path.join(BASE_DIR, "embeddings")
EMBEDDINGS_PATH = "../resnet50_embeddings"  # Path updated according to the user's ls output
RAW_WSI_SLIDES_PATH = r"E:\IPD Brain Dataset\images"
PATCHES_PATH = r"F:\IPD Brain Dataset\patches"
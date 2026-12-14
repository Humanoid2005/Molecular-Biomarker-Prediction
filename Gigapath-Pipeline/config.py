import os

from env import nas
NAS_SERVER_IP, SHARE_NAME = nas("PROF")[:2]

#BASE_DIR = rf"\\{NAS_SERVER_IP}\{SHARE_NAME}\sriram-srikanth"
uid = os.getuid()
GVFS_ROOT = f"/run/user/{uid}/gvfs/smb-share:server={NAS_SERVER_IP},share={SHARE_NAME}"
BASE_DIR = os.path.join(GVFS_ROOT, "sriram-srikanth")
PATCHES_PATH = os.path.join(BASE_DIR,"patches")
EMBEDDINGS_PATH = "/home/pathousr4/sriram-srikanth/gigapath-flash-embeddings"
MODEL_PATH = "/home/pathousr4/sriram-srikanth/Histopathological-Biomarker-Predictions/Gigapath-Pipeline/models"
import smbclient

from env import nas
OUT_NAS_IP, OUT_SHARE, OUT_USER, OUT_PASS = nas("EHRC")

print(f"Connecting to NAS {OUT_NAS_IP}...")
smbclient.register_session(OUT_NAS_IP, username=OUT_USER, password=OUT_PASS)

share_path = rf"\\{OUT_NAS_IP}\{OUT_SHARE}"

try:
    # Query the volume statistics over SMB
    stat = smbclient.stat_volume(share_path)
    
    free_gb = stat.actual_available_size / (1024**3)
    total_gb = stat.total_size / (1024**3)
    used_gb = total_gb - free_gb
    
    print("-" * 40)
    print(f"Storage details for {share_path}")
    print("-" * 40)
    print(f"Total Capacity: {total_gb:8.2f} GB")
    print(f"Used Space:     {used_gb:8.2f} GB")
    print(f"Free Space:     {free_gb:8.2f} GB")
    print("-" * 40)
    
except Exception as e:
    print(f"Failed to check storage: {e}")

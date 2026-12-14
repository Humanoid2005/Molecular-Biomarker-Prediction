"""Download the GigaTIME-flash embeddings (one .pth per slide) from the EHRC NAS to a local folder.

Source: //<EHRC_NAS_IP>/<EHRC_NAS_SHARE>/sriram-srikanth/gigatime-flash-embeddings (from .env). Credentials: the *_NAS_USER /
*_NAS_PASS of the codebase's .env entry whose *_NAS_IP is that server (no passwords in this script).

Each worker thread has its own SMB connection (its own smbclient connection_cache): SMB grants request
credits per connection, and threads sharing one connection drain them to 0, after which every request
fails ("Request requires 1 credits but only 0 credits are available"). A failed file closes that thread's
connection, waits, reconnects and starts the file again.

Resumable: a file whose local size equals its NAS size is skipped. Each file is written to <name>.part and
renamed only when complete, so an interrupted run never leaves a truncated .pth (its .part is restarted).
A slide is ~2 GB, so the destination's free space is checked before anything is downloaded.

    python utils/download_embeddings.py --dry-run     # what would be downloaded, and the space it needs
    python utils/download_embeddings.py               # -> F:\\IPD Brain Dataset
    python utils/download_embeddings.py --dest "F:\\IPD Brain Dataset\\gigatime-flash-embeddings" --workers 1
"""
import argparse
import logging
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import smbclient
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.env import nas
from utils.nas_fs_adaptor import _read_env, _unc

SOURCE = "//{}/{}/sriram-srikanth/gigatime-flash-embeddings".format(*nas("EHRC")[:2])
CHUNK = 4 * 1024 * 1024
# smbprotocol logs every keep-alive echo ("Credits granted from the server echo response: 1") at INFO;
# show only its warnings and errors.
for _name in ("smbprotocol", "smbclient", "spnego"):
    logging.getLogger(_name).setLevel(logging.WARNING)

_local = threading.local()


def credentials(server):
    env = _read_env()
    names = [k[:-len("_NAS_IP")] for k, v in env.items() if k.endswith("_NAS_IP") and v == server]
    if not names:
        raise KeyError(f"No *_NAS_IP={server} in the codebase's .env")
    return env[f"{names[0]}_NAS_USER"], env[f"{names[0]}_NAS_PASS"]


def connection(source):
    """This thread's own connection cache, with a session on the source's server."""
    if getattr(_local, "cache", None) is None:
        cache = {}
        user, password = credentials(_unc(source).split("\\")[2])
        smbclient.register_session(_unc(source).split("\\")[2], username=user, password=password,
                                   connection_cache=cache)
        _local.cache = cache
    return _local.cache


def disconnect():
    """Close this thread's connection; the next connection() opens a fresh one."""
    cache = getattr(_local, "cache", None)
    _local.cache = None
    if cache is not None:
        try:
            smbclient.reset_connection_cache(fail_on_error=False, connection_cache=cache)
        except Exception:
            pass


def remote_files(source):
    """{file name: size in bytes} of the .pth files in the NAS folder."""
    entries = smbclient.scandir(_unc(source), connection_cache=connection(source))
    return {e.name: e.stat().st_size for e in entries if e.is_file() and e.name.endswith(".pth")}


def download(source, name, size, dest, retries, bar):
    target = os.path.join(dest, name)
    part = target + ".part"
    for attempt in range(1, retries + 1):
        done = 0
        try:
            with smbclient.open_file(_unc(f"{source}/{name}"), mode="rb", share_access="r",
                                     connection_cache=connection(source)) as src, open(part, "wb") as dst:
                while chunk := src.read(CHUNK):
                    dst.write(chunk)
                    done += len(chunk)
                    bar.update(len(chunk))
            if done != size:
                raise IOError(f"got {done} of {size} bytes")
            os.replace(part, target)
            return
        except Exception as e:
            bar.update(-done)
            disconnect()
            if attempt == retries:
                raise RuntimeError(f"{name}: {e}") from e
            wait = 10 * attempt
            tqdm.write(f"{name}: attempt {attempt}/{retries} failed ({e}); reconnecting in {wait} s")
            time.sleep(wait)


def gb(n):
    return f"{n / 1024 ** 3:,.1f} GB"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=SOURCE, help="NAS folder, //server/share/folder")
    parser.add_argument("--dest", default=r"F:\IPD Brain Dataset", help="Local folder (created if missing)")
    parser.add_argument("--workers", type=int, default=2, help="Files downloaded at the same time (one connection each)")
    parser.add_argument("--retries", type=int, default=5, help="Attempts per file")
    parser.add_argument("--dry-run", action="store_true", help="Only list what would be downloaded")
    args = parser.parse_args()

    files = remote_files(args.source)
    disconnect()
    os.makedirs(args.dest, exist_ok=True)
    have = {n for n, s in files.items()
            if os.path.isfile(os.path.join(args.dest, n)) and os.path.getsize(os.path.join(args.dest, n)) == s}
    todo = {n: s for n, s in sorted(files.items()) if n not in have}
    need, free = sum(todo.values()), shutil.disk_usage(args.dest).free
    print(f"{args.source}: {len(files)} slides, {gb(sum(files.values()))}")
    print(f"{args.dest}: {len(have)} already complete; {len(todo)} to download ({gb(need)}); {gb(free)} free")
    if need > free:
        sys.exit(f"Not enough free space on {args.dest}: need {gb(need)}, have {gb(free)}")
    if args.dry_run or not todo:
        return

    failed = []
    with tqdm(total=need, unit="B", unit_scale=True, unit_divisor=1024, desc="Downloading") as bar, \
            ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(download, args.source, n, s, args.dest, args.retries, bar): n for n, s in todo.items()}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                failed.append(futures[future])
                tqdm.write(f"FAILED {e}")
    print(f"Done: {len(todo) - len(failed)}/{len(todo)} downloaded to {args.dest}")
    if failed:
        sys.exit(f"{len(failed)} failed (rerun to retry them): {', '.join(sorted(failed))}")


if __name__ == "__main__":
    main()

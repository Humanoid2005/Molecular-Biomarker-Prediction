"""Copy the Phikon-v2 embeddings (one .pth per slide) from the EHRC NAS while they are still being uploaded.

Standalone (no other files needed). Reads through the server's NAS mount, as the codebases' configs do:
    /home/pathousr4/sriram-srikanth/ehrc_nas_mount/phikon-v2-embeddings  (= the EHRC NAS share's sriram-srikanth/phikon-v2-embeddings)
 -> /home/pathousr4/sriram-srikanth/phikon-v2-embeddings

Polls the NAS folder until --total (484) slides are complete locally. A NAS file is copied only once its upload is
finished, which needs both:
  1. it is a complete torch.save zip (the zip's central directory is written last, so a partial upload has none),
  2. its size and modification time are unchanged after --settle seconds.
Each file is written to <name>.part, checked (size = NAS size, zip CRCs intact) and only then renamed to <name>,
so an interrupted run never leaves a truncated .pth; rerunning resumes (complete local files are skipped).

    python download_phikonv2_embeddings.py
    python download_phikonv2_embeddings.py --poll 300 --workers 2
"""
import argparse
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

SOURCE = "/home/pathousr4/sriram-srikanth/ehrc_nas_mount/phikon-v2-embeddings"
DEST = "/home/pathousr4/sriram-srikanth/phikon-v2-embeddings"
CHUNK = 4 * 1024 * 1024


def nas_files(source):
    """{file name: (size, mtime)} of the .pth files in the NAS folder."""
    with os.scandir(source) as entries:
        return {e.name: (e.stat().st_size, e.stat().st_mtime) for e in entries
                if e.is_file() and e.name.endswith(".pth")}


def is_complete_zip(path):
    """Reads only the end of the file: a torch.save zip without its central directory is still uploading."""
    try:
        zipfile.ZipFile(path).close()
        return True
    except Exception:
        return False


def local_ok(dest, name, size):
    path = os.path.join(dest, name)
    return os.path.isfile(path) and os.path.getsize(path) == size


def copy(source, dest, name, size, bar):
    """NAS file -> <name>.part -> checked -> <name>."""
    part = os.path.join(dest, name + ".part")
    done = 0
    try:
        with open(os.path.join(source, name), "rb") as src, open(part, "wb") as dst:
            while chunk := src.read(CHUNK):
                dst.write(chunk)
                done += len(chunk)
                bar.update(len(chunk))
        if done != size:
            raise IOError(f"got {done} of {size} bytes (file changed during the copy)")
        with zipfile.ZipFile(part) as z:
            bad = z.testzip()
        if bad is not None:
            raise IOError(f"corrupt zip entry {bad}")
        os.replace(part, os.path.join(dest, name))
    except Exception:
        bar.update(-done)
        if os.path.exists(part):
            os.remove(part)
        raise


def gb(n):
    return f"{n / 1024 ** 3:,.1f} GB"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=SOURCE, help="NAS folder (through the mount)")
    parser.add_argument("--dest", default=DEST, help="Local folder (created if missing)")
    parser.add_argument("--total", type=int, default=484, help="Slides expected in the end")
    parser.add_argument("--poll", type=int, default=300, help="Seconds between NAS checks while uploads are pending")
    parser.add_argument("--settle", type=int, default=30, help="Seconds a file's size and mtime must stay unchanged")
    parser.add_argument("--workers", type=int, default=2, help="Files copied at the same time")
    args = parser.parse_args()
    if not os.path.isdir(args.source):
        sys.exit(f"NAS folder not found: {args.source} (is the NAS mounted?)")
    os.makedirs(args.dest, exist_ok=True)

    while True:
        try:
            files = nas_files(args.source)
        except OSError as e:
            print(f"Could not list {args.source} ({e}); retrying in {args.poll} s")
            time.sleep(args.poll)
            continue
        have = {n for n, (s, _) in files.items() if local_ok(args.dest, n, s)}
        pending = {n: v for n, v in sorted(files.items()) if n not in have}
        print(f"[{time.strftime('%H:%M:%S')}] NAS {len(files)} slides listed; local complete {len(have)}; "
              f"checking {len(pending)} on the NAS", flush=True)

        # Uploads that look finished, then confirmed by an unchanged size and mtime after --settle seconds.
        ready = {n: v for n, v in tqdm(pending.items(), desc="Checking uploads", unit="file")
                 if is_complete_zip(os.path.join(args.source, n))}
        if ready:
            print(f"{len(ready)} look complete; confirming their size is stable for {args.settle} s", flush=True)
            time.sleep(args.settle)
            now = nas_files(args.source)
            ready = {n: v for n, v in ready.items() if now.get(n) == v}

        print(f"[{time.strftime('%H:%M:%S')}] NAS {len(files)}/{args.total} slides; local complete {len(have)}; "
              f"{len(ready)} ready to copy; {len(pending) - len(ready)} still uploading")
        if ready:
            need, free = sum(s for s, _ in ready.values()), shutil.disk_usage(args.dest).free
            if need > free:
                sys.exit(f"Not enough free space on {args.dest}: need {gb(need)}, have {gb(free)}")
            with tqdm(total=need, unit="B", unit_scale=True, unit_divisor=1024, desc="Copying") as bar, \
                    ThreadPoolExecutor(args.workers) as pool:
                futures = {pool.submit(copy, args.source, args.dest, n, s, bar): n for n, (s, _) in ready.items()}
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as e:
                        tqdm.write(f"FAILED {futures[future]}: {e} (retried on the next poll)")

        done = sum(local_ok(args.dest, n, s) for n, (s, _) in files.items())
        if done >= args.total:
            print(f"All {done} slides copied to {args.dest}")
            return
        if not ready:
            time.sleep(args.poll)


if __name__ == "__main__":
    main()

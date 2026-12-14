"""Staged NAS reading for training (pipeline.train_split), in three threads:

- fetch thread: reads the views the compute thread will use, in its order, from the NAS into `directory`
  (local storage, default /dev/shm), as far ahead as `lookahead` views and the `budget_gb` space allow.
- compute thread (the caller): take() a staged view, train / evaluate on the GPU, done().
- clean thread: deletes the views done() released, and wakes the fetch thread when space frees up.

Usage pattern of a slide (in an order known when the epoch starts):
- header (zip index, patch names -> coordinates, the max_instances cap): the same every pass -> read once,
  kept in memory (coordinates and cap indices, ~1-3 MB per slide).
- "train" view (train_patches random / connected patches): new every epoch, used once -> deleted after use.
- "eval" view (eval_patches fixed patches of a val slide): the same bytes every epoch -> as many as fit next to
  the working space (2 x lookahead views) stay staged for every later epoch ("pinned"), the rest are read each
  epoch and deleted after use.
- "full" view (every patch up to max_instances): once, in the final pass, after unpin() dropped the eval views.
"""
import atexit
import math
import os
import queue
import shutil
import threading
from pathlib import Path
import numpy as np
import torch
from services.dataloader import cap_patches, draw, parse_coordinates
from utils.nas_fs_adaptor import PthFile, open_file, read_rows


class _Header:
    """What every read of a slide needs, from one open of its .pth."""

    def __init__(self, path, patch_size, max_instances):
        with PthFile(path) as pth:
            data = pth.data
            embeddings = data["embeddings"]
            coordinates = data["coordinates"].rows() if "coordinates" in data else parse_coordinates(data["patch_names"])
            self.start = pth.data_offset(embeddings.key) + embeddings.offset * embeddings.dtype.itemsize
        self.shape, self.dtype = embeddings.shape, embeddings.dtype
        self.coordinates = coordinates.float()
        if len(self.shape) == 0 or self.shape[0] == 0 or self.coordinates.shape != (self.shape[0], 2):
            raise ValueError(f"{path}: expected nonempty embeddings with one (x, y) per patch")
        self.keep = cap_patches(self.coordinates, patch_size, max_instances)
        self.row_bytes = math.prod(self.shape[1:]) * self.dtype.itemsize


class Stage:
    def __init__(self, datapoints, directory, budget_gb, patch_size=256, max_instances=0, patches=0,
                 eval_patches=0, connected=False, lookahead=4):
        self.paths = {Path(p).stem: p for p, _ in datapoints}
        self.dir = Path(directory)
        shutil.rmtree(self.dir, ignore_errors=True)  # left over from a crashed run
        self.dir.mkdir(parents=True)
        atexit.register(shutil.rmtree, self.dir, True)
        self.budget, self.lookahead = budget_gb * 1e9, lookahead
        self.patch_size, self.max_instances = patch_size, max_instances
        self.patches, self.eval_patches, self.connected = patches, eval_patches, connected
        self.headers = {}
        self.ready = {}        # (name, view) -> (file, coordinates, bytes): staged
        self.pinned = set()    # names whose eval view stays staged for every pass
        self.pinned_bytes = 0
        self.pin = True        # False after unpin()
        self.pending = set()   # staged views the compute thread has not finished yet
        self.used = 0          # bytes staged or being fetched
        self.error = None
        self.cond = threading.Condition()
        self.plan, self.trash = queue.Queue(), queue.Queue()
        self.threads = [threading.Thread(target=self._fetch, daemon=True),
                        threading.Thread(target=self._clean, daemon=True)]
        for t in self.threads:
            t.start()

    def submit(self, items):
        """Queue [(slide name, view)] in the order take() will ask for them."""
        for item in items:
            self.plan.put(item)

    def take(self, name, view):
        """-> (embeddings [N, 16, 16, 42], memory-mapped from the staged file; coordinates [N, 2]), once staged."""
        with self.cond:
            while (name, view) not in self.ready:
                if self.error:
                    raise RuntimeError("Fetch thread failed") from self.error
                self.cond.wait()
            file, coordinates, _ = self.ready[(name, view)]
        return torch.from_numpy(np.load(file, mmap_mode="c")), coordinates

    def done(self, name, view):
        """The compute thread is finished with this view: deleted, unless it is a pinned eval view."""
        with self.cond:
            self.pending.discard((name, view))
            if not (view == "eval" and name in self.pinned):
                self.trash.put(self.ready.pop((name, view)))
            self.cond.notify_all()

    def unpin(self):
        """Delete the pinned eval views (before the full-slide pass, which needs the space)."""
        with self.cond:
            self.pin = False
            for name in self.pinned:
                self.trash.put(self.ready.pop((name, "eval")))
            self.pinned.clear()
            self.pinned_bytes = 0

    def close(self):
        self.plan.put(None)
        self.trash.put(None)
        for t in self.threads:
            t.join()
        shutil.rmtree(self.dir, ignore_errors=True)

    def _index(self, name, header, view):
        """Rows of the view (sorted; None = every row)."""
        if view == "full":
            return header.keep
        graph = dict(coordinates=header.coordinates, patch_size=self.patch_size) if self.connected else {}
        n = self.patches if view == "train" else self.eval_patches
        return draw(self.paths[name], header.shape[0], header.keep, n, view == "eval", **graph)

    def _fetch(self):
        try:
            while (item := self.plan.get()) is not None:
                name, view = item
                with self.cond:
                    if item in self.ready:  # a pinned eval view, staged in an earlier pass
                        continue
                if name not in self.headers:
                    self.headers[name] = _Header(self.paths[name], self.patch_size, self.max_instances)
                header = self.headers[name]
                index = self._index(name, header, view)
                index = np.arange(header.shape[0]) if index is None else index.numpy()
                size = len(index) * header.row_bytes
                with self.cond:  # room for it (always when nothing is waiting: one view may exceed the budget)
                    while self.pending and (len(self.pending) >= self.lookahead or self.used + size > self.budget):
                        self.cond.wait()
                    self.used += size
                file = self.dir / f"{name}.{view}.npy"
                out = np.lib.format.open_memmap(file, mode="w+", dtype=torch.empty(0, dtype=header.dtype).numpy().dtype,
                                                shape=(len(index), *header.shape[1:]))
                with open_file(self.paths[name]) as f:
                    read_rows(f, header.start, header.shape, header.dtype, index, out)
                out.flush()
                del out
                with self.cond:
                    self.ready[item] = (file, header.coordinates[torch.from_numpy(index)], size)
                    self.pending.add(item)
                    reserve = 2 * self.lookahead * size  # working space for the views passing through
                    if view == "eval" and self.pin and self.pinned_bytes + size <= self.budget - reserve:
                        self.pinned.add(name)
                        self.pinned_bytes += size
                    self.cond.notify_all()
        except BaseException as e:
            with self.cond:
                self.error = e
                self.cond.notify_all()

    def _clean(self):
        while (item := self.trash.get()) is not None:
            file, _, size = item
            file.unlink(missing_ok=True)  # a tensor still mapped keeps its pages until released
            with self.cond:
                self.used -= size
                self.cond.notify_all()

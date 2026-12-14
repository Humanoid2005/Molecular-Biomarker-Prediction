"""Embedding .pth files on the NAS (SMB, through smbprotocol) or on a local disk, through the same calls.

Remote paths are written "//<server>/<share>/<folder>" (or with backslashes). Credentials come from the
codebase's .env: the <NAME>_NAS_USER / <NAME>_NAS_PASS whose <NAME>_NAS_IP is that server. Every process
(including each DataLoader worker) registers its own SMB session on first use.

PthFile reads a torch.save file without downloading all of it: the small pickle (patch names, shapes) is
read whole, a tensor's rows only on request. torch.save writes each tensor's bytes uncompressed in a zip
entry, so row i of a contiguous tensor is at a fixed offset. A GigaTIME-flash slide is ~2 GB
(~21 KB per patch), so a training step that uses 8000 of ~100k patches moves ~170 MB instead.
"""
import io
import math
import os
import pickle
import struct
import zipfile
import numpy as np
import torch

from utils.env import ENV_PATH, read_env as _read_env
_sessions = set()


def is_remote(path):
    return str(path).replace("\\", "/").startswith("//")


def _unc(path):
    return "\\\\" + str(path).replace("/", "\\").lstrip("\\")


def _smbclient(path):
    """smbclient, with a session for this path's server registered in this process."""
    import smbclient
    server = _unc(path).split("\\")[2]
    if server not in _sessions:
        env = _read_env()
        names = [k[:-len("_NAS_IP")] for k, v in env.items() if k.endswith("_NAS_IP") and v == server]
        if not names:
            raise KeyError(f"No *_NAS_IP={server} in {ENV_PATH}")
        smbclient.ClientConfig(session_timeout=36000)
        smbclient.register_session(server, username=env[f"{names[0]}_NAS_USER"],
                                   password=env[f"{names[0]}_NAS_PASS"])
        _sessions.add(server)
    return smbclient


def open_file(path):
    """Binary, seekable reader."""
    if is_remote(path):
        # share_access="r": other handles (other DataLoader workers) may read the file at the same time.
        return _smbclient(path).open_file(_unc(path), mode="rb", share_access="r")
    f = open(path, "rb")
    # Readahead off (Linux): rows are read at scattered offsets, and on a network mount (the NAS through the
    # kernel CIFS client) readahead would fetch far more than each row. Benchmark on the server, 8000 rows
    # (172 MB) per slide: CIFS mount + POSIX_FADV_RANDOM 19 s, smbprotocol 42 s (bench_reads.py).
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
    return f


def listdir(path):
    if is_remote(path):
        return _smbclient(path).listdir(_unc(path))
    return os.listdir(path)


class LazyTensor:
    """A tensor inside a PthFile; its bytes are read only by rows()."""

    def __init__(self, pth, key, dtype, offset, size, stride):
        self.pth, self.key, self.dtype, self.offset = pth, key, dtype, offset
        self.shape = torch.Size(size)
        contiguous = [math.prod(size[i + 1:]) for i in range(len(size))]
        if list(stride) != contiguous:
            raise ValueError(f"{pth.path}: only contiguous tensors can be read by rows")

    def __len__(self):
        return self.shape[0]

    def rows(self, index=None, shared=False):
        """Rows `index` (sorted, unique; None = all) as a tensor.

        One read per run of consecutive rows, on this file's handle. shared=True (DataLoader workers): the
        bytes are read straight into shared memory, so handing the tensor to the main process copies nothing.
        """
        index = np.arange(len(self)) if index is None else np.asarray(index, dtype=np.int64)
        if len(index) and (np.any(np.diff(index) <= 0) or index[0] < 0 or index[-1] >= len(self)):
            raise ValueError("Row indices must be sorted, unique and in range")
        row = math.prod(self.shape[1:]) * self.dtype.itemsize
        start = self.pth.data_offset(self.key) + self.offset * self.dtype.itemsize

        if len(index) == 0:
            return torch.empty(0, *self.shape[1:], dtype=self.dtype)

        out = torch.empty(len(index) * row, dtype=torch.uint8)
        if shared:
            out.share_memory_()
        read_rows(self.pth.file, start, self.shape, self.dtype, index, out.numpy())
        return out.view(self.dtype).view(len(index), *self.shape[1:])


def read_rows(f, start, shape, dtype, index, out):
    """Rows `index` (sorted, unique, in range) of a contiguous tensor (shape, dtype) whose bytes start at `start`
    in the open file f, into the writable buffer out: one read per run of consecutive rows."""
    row = math.prod(shape[1:]) * dtype.itemsize
    view = memoryview(out).cast("B")
    pos = 0
    breaks = np.flatnonzero(np.diff(index) != 1) + 1
    for first, last in zip(np.r_[0, breaks], np.r_[breaks, len(index)]):
        size = (last - first) * row
        f.seek(start + int(index[first]) * row)
        _read_exact(f, view[pos:pos + size])
        pos += size


def _read_exact(f, view):
    while len(view):
        n = f.readinto(view)
        if not n:
            raise EOFError("File ended inside a tensor")
        view = view[n:]


class _Unpickler(pickle.Unpickler):
    """torch.save's data.pkl with tensors as LazyTensor. Like torch.load(weights_only=True), only plain
    data and tensors are accepted."""

    def __init__(self, data, pth):
        super().__init__(data)
        self.pth = pth

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, size, stride, *_: LazyTensor(self.pth, storage[0], storage[1], offset, size, stride)
        if (module, name) == ("collections", "OrderedDict") or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{self.pth.path}: unexpected object {module}.{name}")

    def persistent_load(self, saved_id):
        _, storage_type, key, _, _ = saved_id
        return key, torch.uint8 if storage_type is torch.UntypedStorage else storage_type._dtype  # as torch.load


class PthFile:
    """with PthFile(path) as pth: pth.data is the saved object, its tensors LazyTensor."""

    def __init__(self, path):
        self.path = path
        self.file = open_file(path)
        try:
            with zipfile.ZipFile(self.file) as archive:
                self.entries = {info.filename: info for info in archive.infolist()}
                pkl = next((name for name in self.entries if name.endswith("data.pkl")), None)
                if pkl is None:
                    raise ValueError(f"{path}: not a torch.save zip file")
                self.prefix = pkl[:-len("data.pkl")]
                byteorder = self.prefix + "byteorder"
                if byteorder in self.entries and archive.read(byteorder) != b"little":
                    raise ValueError(f"{path}: big-endian tensors")
                self.data = _Unpickler(io.BytesIO(archive.read(pkl)), self).load()
        except Exception:
            self.file.close()
            raise

    def data_offset(self, key):
        """Byte offset of a storage's data: after the zip local header, whose extra field torch uses
        for alignment."""
        info = self.entries[f"{self.prefix}data/{key}"]
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{self.path}: compressed tensor data")
        self.file.seek(info.header_offset)
        header = self.file.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError(f"{self.path}: bad zip entry for storage {key}")
        name_length, extra_length = struct.unpack("<HH", header[26:30])
        return info.header_offset + 30 + name_length + extra_length

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

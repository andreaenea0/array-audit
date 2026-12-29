"""Read-only local array sources, snapshot checks and bounded block indexing."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import numpy as np

from .diagnostics import LogicalHash

ArraySource = str | os.PathLike | np.ndarray


def _memory_source(array, dataset, allow_complex):
    """Borrow a plain array. Hash logical values alone, never its backing store."""
    if type(array) not in (np.ndarray, np.memmap):
        raise ValueError("use a plain ndarray or memmap, resolve masks and units first")
    if dataset is not None:
        raise ValueError("ndarray inputs do not take a dataset selector")
    if not _supported_dtype(array.dtype, allow_complex):
        raise ValueError(f"unsupported ndarray dtype {array.dtype}")
    view = np.asarray(array).view()
    view.flags.writeable = False
    digest = LogicalHash(view.dtype, view.shape)
    with np.nditer(
        view,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        order="C",
        buffersize=65536,
    ) as blocks:
        for block in blocks:
            digest.update(block)
    return view, {
        "format": "ndarray",
        "shape": list(view.shape),
        "dtype": view.dtype.str,
        "sha256_scope": "logical_array_bits",
        "sha256": digest.hexdigest(),
    }


def fingerprint(path: Path) -> tuple[str, tuple[int, ...]]:
    """Digest file content once and detect obvious concurrent modifications."""

    def stamp(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    with path.open("rb") as f:
        opened = os.fstat(f.fileno())
        before = stamp(opened)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("input must be a regular file")
        h = hashlib.sha256()
        while block := f.read(1024 * 1024):
            h.update(block)
        after = stamp(os.fstat(f.fileno()))
        if before != after or before != snapshot_stamp(path):
            raise ValueError("input changed while hashing")
    return h.hexdigest(), before


def snapshot_stamp(path: Path) -> tuple[int, ...]:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _supported_dtype(dtype, allow_complex):
    if allow_complex and dtype.kind == "c":
        return dtype.itemsize in (8, 16)
    return dtype.kind in "biuf" and dtype.itemsize <= 8


def open_array(path: Path, *, allow_complex=False) -> np.ndarray:
    if path.suffix.lower() != ".npy" or not path.is_file():
        raise ValueError("expected an existing local .npy file")
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except EOFError as exc:
        raise ValueError("empty or incomplete NPY input") from exc
    if not isinstance(array, np.ndarray):
        if hasattr(array, "close"):
            array.close()
        raise ValueError("expected a single NPY array, not an archive")
    if not _supported_dtype(array.dtype, allow_complex):
        raise ValueError(
            "only bool, <=64-bit integer and <=64-bit real floating arrays are supported"
        )
    return array


def _store_paths(root: Path):
    """Enumerate a local Zarr store without following symlinks."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a local Zarr directory, not a symlink")
    entries = []

    def raise_walk_error(error):
        raise error

    for directory, dirs, files in os.walk(
        root, followlinks=False, onerror=raise_walk_error
    ):
        for name in sorted(dirs + files):
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ValueError(
                    "Zarr stores must contain only regular files/directories"
                )
            if stat.S_ISREG(mode):
                entries.append(path)
    return sorted(entries, key=lambda p: p.relative_to(root).as_posix())


def _store_stamp(root: Path):
    return snapshot_stamp(root), tuple(
        (p.relative_to(root).as_posix(), snapshot_stamp(p)) for p in _store_paths(root)
    )


def _store_fingerprint(root: Path):
    """Digest every regular file with unambiguous relative-name framing."""
    before = _store_stamp(root)
    h = hashlib.sha256(b"array-audit:zarr-store:v1\0")
    for name, old_stamp in before[1]:
        encoded = name.encode("utf-8")
        digest, stamp = fingerprint(root / name)
        if stamp != old_stamp:
            raise ValueError("Zarr store changed while hashing")
        h.update(len(encoded).to_bytes(8, "big"))
        h.update(encoded)
        h.update(bytes.fromhex(digest))
    if _store_stamp(root) != before:
        raise ValueError("Zarr store changed while hashing")
    return h.hexdigest(), before


def _dataset_parts(name):
    if name is None:
        return []
    if not isinstance(name, str) or "\0" in name:
        raise ValueError("expected an internal dataset path without NUL characters")
    parts = name.strip("/").split("/")
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("dataset must be a nonempty internal path")
    return parts


def _netcdf_classic(path):
    if path.suffix.lower() != ".nc":
        return False
    if not path.is_file():
        raise ValueError("expected an existing local NetCDF file")
    with path.open("rb") as f:
        return f.read(4) in (b"CDF\x01", b"CDF\x02")


class _NetCDFClassicView:
    """Lazy raw variable access; do not retain a view of the scipy mmap."""

    def __init__(self, file, name):
        self.file, self.name = file, name
        self.shape = tuple(file.variables[name].shape)
        self.dtype = file.variables[name].data.dtype

    def __getitem__(self, index):
        # Copy only the requested block. The mmap may be closed at the end of
        # comparison without leaving references to its backing buffer.
        return np.array(self.file.variables[self.name].data[index], copy=True)


class Fingerprints:
    """Share a digest across selectors on one immutable container in a run."""

    def __init__(self):
        self._seen = {}

    def get(self, path, before, digest_file):
        # Do not resolve symlinks or collapse '..' across symlink boundaries.
        key = path.absolute()
        if key not in self._seen:
            self._seen[key] = digest_file(path)
        digest, stamp = self._seen[key]
        if stamp != before:
            raise ValueError("input changed between reads")
        return digest, stamp


def _open_source(stack, path, dataset, *, allow_complex=False, fingerprints=None):
    if isinstance(path, np.ndarray):
        return _memory_source(path, dataset, allow_complex)
    path = Path(path)
    if fingerprints is None:
        fingerprints = Fingerprints()
    if path.suffix.lower() == ".npy":
        if dataset is not None:
            raise ValueError("NPY inputs do not take a dataset selector")
        before = snapshot_stamp(path)
        array = open_array(path, allow_complex=allow_complex)
        digest, stamp = fingerprints.get(path, before, fingerprint)

        def restamp():
            return snapshot_stamp(path)

        metadata = {}
    elif _netcdf_classic(path):
        if dataset is None:
            raise ValueError("classic NetCDF inputs require a variable selector")
        try:
            from scipy.io import netcdf_file
        except ImportError as exc:
            raise ValueError(
                "classic NetCDF support requires pip install 'array-audit[netcdf]'"
            ) from exc
        parts = _dataset_parts(dataset)
        if len(parts) != 1:
            raise ValueError("classic NetCDF variable selector must be a root variable")
        before = snapshot_stamp(path)
        file = stack.enter_context(
            netcdf_file(path, "r", mmap=True, maskandscale=False)
        )
        if parts[0] not in file.variables:
            raise ValueError("NetCDF variable not found")
        array = _NetCDFClassicView(file, parts[0])
        digest, stamp = fingerprints.get(path, before, fingerprint)

        def restamp():
            return snapshot_stamp(path)

        metadata = {
            "format": "netcdf_classic_raw",
            "dataset": "/" + parts[0],
            "sha256_scope": "entire_container",
        }
    elif path.suffix.lower() in (".h5", ".hdf5", ".hdf", ".nc"):
        if not path.is_file():
            raise ValueError("expected an existing local HDF5 file")
        if dataset is None:
            raise ValueError("HDF5 inputs require a dataset selector")
        try:
            import h5py
        except ImportError as exc:
            raise ValueError(
                "HDF5 support requires pip install 'array-audit[hdf5]'"
            ) from exc
        before = snapshot_stamp(path)
        node = stack.enter_context(h5py.File(path, "r"))
        parts = _dataset_parts(dataset)
        for part in parts:
            if not isinstance(node, h5py.Group) or not isinstance(
                node.get(part, getlink=True), h5py.HardLink
            ):
                raise ValueError("HDF5 dataset must use internal hard links only")
            node = node[part]
        if not isinstance(node, h5py.Dataset) or node.shape is None:
            raise ValueError("HDF5 selector must identify a non-null dataset")
        if node.is_virtual or node.external:
            raise ValueError(
                "virtual and externally stored HDF5 datasets are unsupported"
            )
        array = node
        digest, stamp = fingerprints.get(path, before, fingerprint)

        def restamp():
            return snapshot_stamp(path)

        metadata = {
            "format": "netcdf4_hdf5_raw" if path.suffix.lower() == ".nc" else "hdf5",
            "dataset": "/" + "/".join(parts),
            "sha256_scope": "entire_container",
        }
    elif path.suffix.lower() == ".zarr":
        try:
            import zarr
        except ImportError as exc:
            raise ValueError(
                "Zarr support requires pip install 'array-audit[zarr]'"
            ) from exc
        before = _store_stamp(path)
        try:
            node = zarr.open(str(path), mode="r")
            parts = _dataset_parts(dataset)
            for part in parts:
                node = node[part]
        except (KeyError, ValueError, TypeError, OSError) as exc:
            raise ValueError(f"cannot open Zarr array: {exc}") from exc
        if not isinstance(node, zarr.Array):
            raise ValueError("Zarr selector must identify an array")
        array = node
        digest, stamp = fingerprints.get(path, before, _store_fingerprint)

        def restamp():
            return _store_stamp(path)

        metadata = {
            "format": "zarr",
            "dataset": "/" + "/".join(parts),
            "sha256_scope": "relative_names_and_file_sha256",
        }
    else:
        raise ValueError("expected a local .npy, .h5, .hdf5, .hdf, .nc or .zarr input")
    if not _supported_dtype(array.dtype, allow_complex):
        raise ValueError(
            "only bool, <=64-bit integer and <=64-bit real floating arrays are supported"
        )

    def check_unchanged():
        if restamp() != stamp:
            raise ValueError("input changed during comparison")

    # The check runs before the underlying file handle is closed, including
    # for early returns such as shape mismatches.
    stack.callback(check_unchanged)
    return array, {
        "sha256": digest,
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        **metadata,
    }


def _c_order_slices(shape, limit):
    """Yield C-order rectangular blocks of <= limit elements, even for wide rows."""
    if not shape:
        yield ()
        return
    if 0 in shape:
        return
    tail = 1
    axis = len(shape) - 1
    while axis > 0 and tail * shape[axis] <= limit:
        tail *= shape[axis]
        axis -= 1
    width = max(1, limit // tail)
    for prefix in np.ndindex(shape[:axis]):
        for start in range(0, shape[axis], width):
            yield (
                prefix
                + (slice(start, min(start + width, shape[axis])),)
                + (slice(None),) * (len(shape) - axis - 1)
            )

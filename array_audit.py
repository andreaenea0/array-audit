"""Reproducible, bounded-memory comparison of numeric arrays from local NPY, HDF5 and Zarr stores."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
from fractions import Fraction

import numpy as np

VERSION = "0.2.0"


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


def open_array(path: Path) -> np.ndarray:
    if path.suffix.lower() != ".npy" or not path.is_file():
        raise ValueError("expected an existing local .npy file")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.ndarray):
        if hasattr(array, "close"):
            array.close()
        raise ValueError("expected a single NPY array, not an archive")
    if array.dtype.kind not in "biuf" or array.dtype.itemsize > 8:
        raise ValueError("only bool, <=64-bit integer and <=64-bit real floating arrays are supported")
    return array


def _store_paths(root: Path):
    """Enumerate a local Zarr store without following symlinks."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a local Zarr directory, not a symlink")
    entries = []
    def raise_walk_error(error):
        raise error
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=raise_walk_error):
        for name in sorted(dirs + files):
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ValueError("Zarr stores must contain only regular files/directories")
            if stat.S_ISREG(mode):
                entries.append(path)
    return sorted(entries, key=lambda p: p.relative_to(root).as_posix())


def _store_stamp(root: Path):
    return snapshot_stamp(root), tuple(
        (p.relative_to(root).as_posix(), snapshot_stamp(p))
        for p in _store_paths(root)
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
    parts = name.strip("/").split("/")
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("dataset must be a nonempty internal path")
    return parts


def _open_source(stack, path, dataset):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        if dataset is not None:
            raise ValueError("NPY inputs do not take a dataset selector")
        before = snapshot_stamp(path)
        array = open_array(path)
        digest, stamp = fingerprint(path)
        restamp = lambda: snapshot_stamp(path)
        metadata = {}
    elif path.suffix.lower() in (".h5", ".hdf5", ".hdf"):
        if not path.is_file():
            raise ValueError("expected an existing local HDF5 file")
        if dataset is None:
            raise ValueError("HDF5 inputs require a dataset selector")
        try:
            import h5py
        except ImportError as exc:
            raise ValueError("HDF5 support requires pip install 'array-audit[hdf5]'") from exc
        before = snapshot_stamp(path)
        node = stack.enter_context(h5py.File(path, "r"))
        parts = _dataset_parts(dataset)
        for part in parts:
            if not isinstance(node, h5py.Group) or not isinstance(
                    node.get(part, getlink=True), h5py.HardLink):
                raise ValueError("HDF5 dataset must use internal hard links only")
            node = node[part]
        if not isinstance(node, h5py.Dataset) or node.shape is None:
            raise ValueError("HDF5 selector must identify a non-null dataset")
        if node.is_virtual or node.external:
            raise ValueError("virtual and externally stored HDF5 datasets are unsupported")
        array = node
        digest, stamp = fingerprint(path)
        restamp = lambda: snapshot_stamp(path)
        metadata = {"format": "hdf5", "dataset": "/" + "/".join(parts),
                    "sha256_scope": "entire_container"}
    elif path.suffix.lower() == ".zarr":
        try:
            import zarr
        except ImportError as exc:
            raise ValueError("Zarr support requires pip install 'array-audit[zarr]'") from exc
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
        digest, stamp = _store_fingerprint(path)
        restamp = lambda: _store_stamp(path)
        metadata = {"format": "zarr", "dataset": "/" + "/".join(parts),
                    "sha256_scope": "relative_names_and_file_sha256"}
    else:
        raise ValueError("expected a local .npy, .h5, .hdf5, .hdf, or .zarr input")
    if array.dtype.kind not in "biuf" or array.dtype.itemsize > 8:
        raise ValueError("only bool, <=64-bit integer and <=64-bit real floating arrays are supported")
    if before != stamp:
        raise ValueError("input changed while opening")
    return array, digest, stamp, restamp, metadata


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
            yield prefix + (slice(start, min(start + width, shape[axis])),) + (
                slice(None),) * (len(shape) - axis - 1)


def _paired_chunks(a, b, limit):
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        with np.nditer([a, b], flags=["external_loop", "buffered", "zerosize_ok"],
                       op_flags=[["readonly"], ["readonly"]], order="C",
                       buffersize=limit) as iterator:
            yield from iterator
    else:
        for index in _c_order_slices(a.shape, limit):
            yield np.asarray(a[index]).reshape(-1), np.asarray(b[index]).reshape(-1)


def finite_float_or_none(x) -> float | None:
    val = float(x)
    return val if math.isfinite(val) else None


def compare(reference: Path, candidate: Path, *, atol: float = 0.0,
            rtol: float = 0.0, equal_nan: bool = False,
            chunk_elements: int = 262144, reference_dataset=None,
            candidate_dataset=None) -> dict:
    """Compare equal-shape, equal-dtype local arrays with reference-based tolerance."""
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if not isinstance(chunk_elements, int) or chunk_elements <= 0:
        raise ValueError("chunk_elements must be a positive integer")
    with ExitStack() as stack:
        a, ad, a_stamp, a_restamp, a_meta = _open_source(stack, reference, reference_dataset)
        b, bd, b_stamp, b_restamp, b_meta = _open_source(stack, candidate, candidate_dataset)
        return _compare_open(a, b, ad, bd, a_stamp, b_stamp, a_restamp, b_restamp,
                             a_meta, b_meta, atol, rtol, equal_nan, chunk_elements)


def _compare_open(a, b, ad, bd, a_stamp, b_stamp, a_restamp, b_restamp,
                  a_meta, b_meta, atol, rtol, equal_nan, chunk_elements):
    receipt = {
        "schema_version": 1,
        "tool_version": VERSION,
        "numpy_version": np.__version__,
        "floating_accumulator": {
            "mantissa_bits_excluding_implicit_bit": int(np.finfo(np.longdouble).nmant),
            "max_binary_exponent": int(np.finfo(np.longdouble).maxexp),
        },
        "reference": {"sha256": ad, "shape": list(a.shape), "dtype": a.dtype.str, **a_meta},
        "candidate": {"sha256": bd, "shape": list(b.shape), "dtype": b.dtype.str, **b_meta},
        "atol": atol, "rtol": rtol, "equal_nan": equal_nan,
    }
    if a.shape != b.shape or a.dtype.str != b.dtype.str:
        receipt.update(passed=False, reason="shape_or_dtype_mismatch",
                       statistics=None)
        if a_restamp() != a_stamp or b_restamp() != b_stamp:
            raise ValueError("input changed during comparison")
        return receipt

    count = exact = tolerant = finite = nan_pairs = inf_pairs = 0
    nonfinite_mismatch = undefined_relative = 0
    max_abs = 0
    max_rel = np.longdouble(0)
    rel_overflow = abs_overflow = False
    first_exact = first_tolerant = None
    floating = a.dtype.kind == "f"
    atol_fraction, rtol_fraction = Fraction(atol), Fraction(rtol)
    for x, y in _paired_chunks(a, b, chunk_elements):
        n = x.size
        if floating:
            fin = np.isfinite(x) & np.isfinite(y)
            both_nan = np.isnan(x) & np.isnan(y)
            same_inf = np.isinf(x) & np.isinf(y) & (x == y)
            eq = (x == y) | (both_nan & equal_nan)
            ok = eq.copy()
            finite += int(fin.sum())
            nan_pairs += int(both_nan.sum())
            inf_pairs += int(same_inf.sum())
            nonfinite_mismatch += int((~fin & ~eq).sum())
            indices = np.flatnonzero(fin)
            if indices.size:
                # Widen float32/64 arithmetic where supported, without
                # changing equality semantics of original values.
                v = x[fin].astype(np.longdouble)
                w = y[fin].astype(np.longdouble)
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    d = np.abs(v - w)
                    limit = np.longdouble(atol) + np.longdouble(rtol) * np.abs(v)
                    close = d <= limit
                    # Platforms on which longdouble equals float64 need an
                    # exact fallback when subtraction or tolerance overflows.
                    bad = ~np.isfinite(d) | ~np.isfinite(limit)
                    for j in np.flatnonzero(bad):
                        r, c = Fraction(float(v[j])), Fraction(float(w[j]))
                        close[j] = abs(c-r) <= atol_fraction + rtol_fraction*abs(r)
                    local_abs = d.max()
                    abs_overflow |= not np.isfinite(local_abs)
                    max_abs = max(max_abs, local_abs)
                    undef = (v == 0) & (d != 0)
                    undefined_relative += int(undef.sum())
                    nz = v != 0
                    if nz.any():
                        ratios = d[nz] / np.abs(v[nz])
                        overflow_diff = ~np.isfinite(d[nz])
                        if overflow_diff.any():
                            # Dividing first avoids overflow of a
                            # representable relative error (e.g. 2).
                            ratios[overflow_diff] = np.abs(
                                1 - w[nz][overflow_diff] / v[nz][overflow_diff])
                        rel_overflow |= not np.isfinite(ratios).all()
                        finite_ratios = ratios[np.isfinite(ratios)]
                        if finite_ratios.size:
                            max_rel = max(max_rel, finite_ratios.max())
                ok[indices] = close
        else:
            # Exact integer differences, including opposite int64 limits
            # and uint64 values indistinguishable as float64.
            eq = x == y
            ok = eq.copy()
            finite += n
            for j in np.flatnonzero(~eq):
                ref, cand = int(x[j]), int(y[j])
                d = abs(cand-ref)
                max_abs = max(max_abs, d)
                if ref:
                    max_rel = max(max_rel, np.longdouble(d)/np.longdouble(abs(ref)))
                elif d:
                    undefined_relative += 1
                ok[j] = d <= atol_fraction + rtol_fraction*abs(ref)
        exact += int(eq.sum())
        tolerant += int(ok.sum())
        if first_exact is None and not eq.all():
            first_exact = count + int(np.flatnonzero(~eq)[0])
        if first_tolerant is None and not ok.all():
            first_tolerant = count + int(np.flatnonzero(~ok)[0])
        count += n
    if a_restamp() != a_stamp or b_restamp() != b_stamp:
        raise ValueError("input changed during comparison")
    def unravel(index):
        return None if index is None else list(np.unravel_index(index, a.shape))
    # JSON has no standard numeric Infinity/NaN. Null is accompanied by
    # a reason flag/count so it cannot be confused with a zero error.
    abs_value = finite_float_or_none(max_abs) if floating else int(max_abs)
    rel_value = (None if undefined_relative or rel_overflow
                 else finite_float_or_none(max_rel))
    receipt.update(passed=(tolerant == count), reason="compared",
        statistics={
            "elements": count,
            "exact_matches": exact,
            "tolerance_matches": tolerant,
            "finite_pairs": finite,
            "nan_pairs": nan_pairs,
            "same_sign_inf_pairs": inf_pairs,
            "nonfinite_mismatches": nonfinite_mismatch,
            "first_exact_mismatch": None if first_exact is None else [int(i) for i in unravel(first_exact)],
            "first_tolerance_mismatch": None if first_tolerant is None else [int(i) for i in unravel(first_tolerant)],
            "max_absolute_error": abs_value if finite else None,
            "max_absolute_error_overflow": bool(abs_overflow or (floating and finite and abs_value is None)),
            "max_reference_relative_error": rel_value if finite else None,
            "relative_error_overflow": bool(rel_overflow or (finite and not undefined_relative and rel_value is None)),
            "zero_reference_nonzero_candidate": undefined_relative,
        })
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-dataset", help="internal HDF5/Zarr dataset path")
    parser.add_argument("--candidate-dataset", help="internal HDF5/Zarr dataset path")
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--equal-nan", action="store_true")
    parser.add_argument("--chunk-elements", type=int, default=262144)
    args = parser.parse_args(argv)
    try:
        result = compare(args.reference, args.candidate, atol=args.atol,
                         rtol=args.rtol, equal_nan=args.equal_nan,
                         chunk_elements=args.chunk_elements,
                         reference_dataset=args.reference_dataset,
                         candidate_dataset=args.candidate_dataset)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0 if result["passed"] else 1
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        print(f"array-audit: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Audit a pinned, public NCEP reanalysis subset across storage formats.

Download the original example file separately from its pinned public URL
(documented in README). This script reads, but never changes or publishes, it.
The deliberately altered physical field is NOT an official NOAA product.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import zarr
from scipy.io import netcdf_file

from array_audit import compare

SOURCE_SHA256 = "c606b89c35970a2983b914b76df4adbb409003ef34aa7cfd7f582e41f307482b"


def run(path, root):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError("the supplied file does not match the pinned public example")
    # Classic NetCDF is decoded explicitly here; Array Audit compares the
    # resulting arrays, not the semantic CF coordinates or variable metadata.
    with netcdf_file(path, "r", mmap=False, maskandscale=False) as f:
        air = f.variables["air"]
        if (
            air.units != b"degK"
            or air.data.dtype.kind != "i"
            or air.data.dtype.itemsize != 2
        ):
            raise ValueError("unexpected source units or stored integer dtype")
        if "missing_value" in air._attributes or "_FillValue" in air._attributes:
            raise ValueError("this pinned example expects no flagged missing values")
        scale = float(air.scale_factor)
        offset = float(air._attributes.get("add_offset", 0.0))
        if not (scale == 0.01 and offset == 0.0):
            raise ValueError("unexpected CF scale/offset")
        raw = air.data.astype(np.int16)
    source_copy = root / "source-packed.npy"
    np.save(source_copy, raw.astype(">i2"))
    original = compare(path, source_copy, reference_dataset="air", chunk_elements=20000)
    assert original["passed"]
    a = root / "raw.npy"
    b = root / "raw.zarr"
    c = root / "raw.h5"
    np.save(a, raw)
    zarr.create_array(store=str(b), data=raw, chunks=(32, 25, 53))
    with h5py.File(c, "w") as f:
        f.create_dataset("air", data=raw, chunks=(16, 25, 53), compression="gzip")
    x = compare(a, b, chunk_elements=20000)
    y = compare(a, c, candidate_dataset="air", chunk_elements=7777)
    assert x["passed"] and y["passed"]
    assert (
        x["diagnostics"]["logical_bit_sha256"]["reference"]
        == x["diagnostics"]["logical_bit_sha256"]["candidate"]
    )
    assert (
        y["diagnostics"]["logical_bit_sha256"]["reference"]
        == y["diagnostics"]["logical_bit_sha256"]["candidate"]
    )
    assert (
        original["diagnostics"]["logical_bit_sha256"]["reference"]
        == x["diagnostics"]["logical_bit_sha256"]["reference"]
    )

    # Explicit Kelvin conversion followed by a controlled, artificial defect.
    physical = (raw.astype(np.float64) * scale + offset).astype(np.float32)
    reference = root / "kelvin.npy"
    candidate = root / "candidate.h5"
    np.save(reference, physical)
    physical[20:24, 10:13, 20:25] += np.float32(0.1)
    with h5py.File(candidate, "w") as f:
        f.create_dataset("air", data=physical, chunks=(16, 25, 53))
    r = compare(
        reference,
        candidate,
        candidate_dataset="air",
        atol=0.01,
        rtol=0.0,
        chunk_elements=20000,
    )
    assert r["diagnostics"]["failed_elements"] == 60
    assert r["diagnostics"]["failure_bounds_inclusive"] == {
        "min": [20, 10, 20],
        "max": [23, 12, 24],
    }
    return {
        "source_sha256": digest.hexdigest(),
        "shape": list(raw.shape),
        "packed_scale_to_kelvin": scale,
        "packed_offset_to_kelvin": offset,
        "roundtrip_netcdf_npy": original,
        "roundtrip_npy_zarr": x,
        "roundtrip_npy_hdf5": y,
        "artificial_kelvin_defect": r,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="array-audit-reanalysis-") as tmp:
        result = run(args.input, Path(tmp))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

"""Reproducible manufactured 3-D heat-equation benchmark (synthetic, not experimental)."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from array_audit import compare


def run(shape, root, chunk_elements):
    # Analytic eigenmode: u=sin(pi*x)sin(pi*y)sin(pi*z)exp(-3*pi^2*t).
    # Domain [0,1]^3; diffusivity 1 and homogeneous Dirichlet boundaries.
    # Reference evaluates in binary64, then stores binary32. Candidate uses
    # binary32 arithmetic. Generate slabwise, never construct a full grid.
    path_a, path_b = root / "reference.npy", root / "candidate.npy"
    a = np.lib.format.open_memmap(path_a, mode="w+", dtype="f4", shape=shape)
    b = np.lib.format.open_memmap(path_b, mode="w+", dtype="f4", shape=shape)
    yz = [np.linspace(0, 1, n, dtype=np.float64) for n in shape]
    t = 0.01
    plane64 = np.sin(np.pi * yz[1])[:, None] * np.sin(np.pi * yz[2])[None, :]
    plane32 = (
        np.sin(np.float32(np.pi) * yz[1].astype("f4"))[:, None]
        * np.sin(np.float32(np.pi) * yz[2].astype("f4"))[None, :]
    )
    decay64 = np.exp(-3 * np.pi**2 * t)
    decay32 = np.float32(decay64)
    for i, x in enumerate(yz[0]):
        a[i] = np.sin(np.pi * x) * plane64 * decay64
        b[i] = np.sin(np.float32(np.pi) * np.float32(x)) * plane32 * decay32
    a.flush()
    b.flush()
    del a, b
    start = time.perf_counter()
    r = compare(path_a, path_b, atol=5e-7, rtol=1e-6, chunk_elements=chunk_elements)
    elapsed = time.perf_counter() - start
    # Insert exactly one known error in a separate run and check localization.
    b = np.lib.format.open_memmap(path_b, mode="r+")
    where = tuple(n // 2 for n in shape)
    b[where] += np.float32(0.01)
    b.flush()
    del b
    corrupted = compare(
        path_a, path_b, atol=5e-7, rtol=1e-6, chunk_elements=chunk_elements
    )
    assert r["passed"], "unexpected precision regression"
    assert not corrupted["passed"]
    assert corrupted["statistics"]["first_tolerance_mismatch"] == list(where)
    return {
        "problem": "manufactured heat equation eigenmode",
        "shape": list(shape),
        "bytes_per_array": int(np.prod(shape)) * 4,
        "chunk_elements": chunk_elements,
        "comparison_seconds": round(elapsed, 3),
        "reference_comparison": r,
        "injected_error": {
            "coordinate": list(where),
            "detected": not corrupted["passed"],
            "tolerance_failures": corrupted["statistics"]["elements"]
            - corrupted["statistics"]["tolerance_matches"],
            "first_tolerance_mismatch": corrupted["statistics"][
                "first_tolerance_mismatch"
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, default=(128, 256, 256))
    parser.add_argument("--chunk-elements", type=int, default=262144)
    args = parser.parse_args()
    if min(args.shape) < 2:
        parser.error("all three dimensions must be at least 2")
    with tempfile.TemporaryDirectory(prefix="array-audit-heat-") as tmp:
        result = run(tuple(args.shape), Path(tmp), args.chunk_elements)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

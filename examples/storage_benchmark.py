"""Measure bounded HDF5 audit against a conventional eager NumPy comparison.

Synthetic manufactured heat-equation field; use Linux resource.ru_maxrss,
not a theoretical memory claim. Processes are separate. The eager baseline
does less work (no fingerprints, exact tolerance certificate, localization).
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np


def generate(a, b, shape):
    x, y, z = [np.linspace(0, 1, n) for n in shape]
    yz = np.sin(np.pi * y)[:, None] * np.sin(np.pi * z)[None, :]
    scale = np.exp(-3 * np.pi**2 * 0.01)
    with h5py.File(a, "w") as fa, h5py.File(b, "w") as fb:
        chunks = (1, min(shape[1], 128), min(shape[2], 128))
        da = fa.create_dataset("field", shape, dtype="f4", chunks=chunks)
        db = fb.create_dataset("field", shape, dtype="f4", chunks=chunks)
        first_x = shape[0] // 2
        y0, z0 = shape[1] // 2, shape[2] // 2
        count = min(16, shape[0] - first_x)
        for i, v in enumerate(x):
            field = (np.sin(np.pi * v) * yz * scale).astype("f4")
            da[i] = field
            if first_x <= i < first_x + count:
                field = field.copy()
                field[y0 : y0 + 2, z0 : z0 + 3] += np.float32(0.01)
            db[i] = field
    return count * 2 * 3


def worker(mode, a, b, limit):
    import resource

    start = time.perf_counter()
    if mode == "eager":
        with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
            x, y = fa["field"][...], fb["field"][...]
        failed = int(np.count_nonzero(~np.isclose(y, x, atol=5e-7, rtol=1e-6)))
        result = {}
    else:
        from array_audit import compare

        r = compare(
            a,
            b,
            reference_dataset="field",
            candidate_dataset="field",
            atol=5e-7,
            rtol=1e-6,
            chunk_elements=limit,
        )
        failed = r["diagnostics"]["failed_elements"]
        result = {
            "first_failure": r["statistics"]["first_tolerance_mismatch"],
            "failure_bounds": r["diagnostics"]["failure_bounds_inclusive"],
        }
    return {
        "mode": mode,
        "failed_elements": failed,
        "seconds": time.perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, default=(128, 512, 512))
    parser.add_argument("--chunk-elements", type=int, default=262144)
    parser.add_argument("--worker", choices=("eager", "audit"))
    parser.add_argument("--inputs", nargs=2, type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, *args.inputs, args.chunk_elements)))
        return
    if min(args.shape) < 8 or args.chunk_elements <= 0:
        parser.error("each dimension must be >=8; buffer must be positive")
    with tempfile.TemporaryDirectory(prefix="array-audit-benchmark-") as tmp:
        a, b = Path(tmp) / "a.h5", Path(tmp) / "b.h5"
        expected = generate(a, b, args.shape)
        results = []
        for mode in ("eager", "audit"):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                mode,
                "--inputs",
                str(a),
                str(b),
                "--chunk-elements",
                str(args.chunk_elements),
            ]
            results.append(json.loads(subprocess.check_output(command, text=True)))
        assert all(r["failed_elements"] == expected for r in results)
        print(
            json.dumps(
                {
                    "shape": args.shape,
                    "bytes_per_array": int(np.prod(args.shape)) * 4,
                    "expected_failures": expected,
                    "chunk_elements": args.chunk_elements,
                    "runs": results,
                },
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()

"""Measure per-step conservation checks on a synthetic, nonuniform grid (Linux)."""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from array_audit import compare_balance

CELLS = 131072
BLOCK = 65536


def generate(path, steps):
    # For the first two defects a symmetric density change of +/-2^-20
    # spans volumes 1 and 4. In the third, product rounding erases -2^-104.
    eps = 2.0**-52
    w = np.tile([1.0, 4.0], CELLS // 2)
    w[:2] = [1 - eps, 1]
    with h5py.File(path, "w") as f:
        f["volume"] = w
        a, b = [
            f.create_dataset(name, (steps, CELLS), dtype="f8", chunks=(1, BLOCK))
            for name in ("reference", "candidate")
        ]
        for i in range(steps):
            row = np.ones(CELLS)
            if i == 3:
                # The first pair contributes a reference mass of exactly 2.
                row[:4] = [0, 2, 0, 0]
            a[i] = row
            if i in (1, 2):
                row[2:] += (1 if i == 1 else -1) * np.tile(
                    [-(2.0**-20), 2.0**-20], CELLS // 2 - 1
                )
            if i == 3:
                row[:2] = [1 + eps, 1]
            b[i] = row


def measure(path, method):
    import resource

    start = time.perf_counter()
    if method == "audit":
        result = compare_balance(
            path,
            path,
            weights=path,
            reference_dataset="reference",
            candidate_dataset="candidate",
            weights_dataset="volume",
            per_slice=0,
            chunk_elements=BLOCK,
        )
        failures = result["failed_slices"]
    else:
        with h5py.File(path, "r") as f:
            a, b, w = f["reference"], f["candidate"], f["volume"][...]
            if method == "eager":
                x, y = a[...], b[...]
                failures = int(
                    np.count_nonzero((x * w).sum(axis=1) != (y * w).sum(axis=1))
                )
            else:
                failures = sum(
                    int((x * w).sum() != (y * w).sum())
                    for x, y in zip(a, b, strict=True)
                )
    seconds = time.perf_counter() - start
    return {
        "failures": failures,
        "seconds": seconds,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--worker", choices=("eager", "stream", "audit"))
    parser.add_argument("--file", type=Path)
    args = parser.parse_args()
    if sys.platform != "linux" or args.steps < 4 or args.repeat < 1:
        parser.error("requires Linux, >=4 steps and >=1 repetition")
    if args.worker:
        print(json.dumps(measure(args.file, args.worker)))
        return
    print(
        json.dumps(
            {
                "steps": args.steps,
                "cells": CELLS,
                "chunk_elements": BLOCK,
                "repetitions": args.repeat,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "h5py": h5py.__version__,
            }
        )
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.h5"
        generate(path, args.steps)
        for method in ("eager", "stream", "audit"):
            runs = [
                json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            __file__,
                            "--worker",
                            method,
                            "--file",
                            str(path),
                        ],
                        text=True,
                    )
                )
                for _ in range(args.repeat)
            ]
            if method == "audit" and any(run["failures"] != 3 for run in runs):
                raise RuntimeError("expected three exact discrepancies")
            print(
                json.dumps(
                    {
                        "method": method,
                        "medians": {
                            key: statistics.median(r[key] for r in runs)
                            for key in runs[0]
                        },
                        "runs": runs,
                    }
                )
            )


if __name__ == "__main__":
    main()

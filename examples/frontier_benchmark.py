"""Time ordinary scans, frontier construction and in-memory policy queries."""

import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from array_audit import compare, diff, locate, recheck
from array_audit.demo import changed_field, heat_fields


def run(root, repeat, queries):
    a, b = heat_fields(root, (128, 256, 256))
    kwargs = dict(atol=1.5e-7, rtol=2e-7)
    scans, builds, sweeps = [], [], []
    for _ in range(repeat):
        start = time.perf_counter()
        saved = compare(a, b, **kwargs, frontier=True)
        builds.append(time.perf_counter() - start)
        start = time.perf_counter()
        ordinary = compare(a, b, **kwargs)
        scans.append(time.perf_counter() - start)
        assert ordinary == {k: v for k, v in saved.items() if k != "frontier"}
        start = time.perf_counter()
        for i in range(queries):
            recheck(saved, atol=kwargs["atol"], rtol=i * 1e-6 / queries)
        sweeps.append(time.perf_counter() - start)
    trial = root / "trial.npy"
    np.save(trial, changed_field(b, saved))
    changed = compare(a, trial, **kwargs, frontier=True)
    maps = []
    for _ in range(repeat):
        start = time.perf_counter()
        report = locate(saved, a, trial)
        maps.append(time.perf_counter() - start)
    assert report["regressed_elements"] == 1

    comparisons = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(queries):
            change = diff(saved, changed)
        comparisons.append(time.perf_counter() - start)
    assert change["relation"] == "regressed"
    assert (
        report["diagnostics"]["first_failures"][0]["coordinate"]
        == change["regression"]["binding_witness"]["coordinate"]
    )
    if (replay := change["regression"]["replay"]) is not None:
        assert recheck(saved, **replay)["passed"]
        assert not recheck(changed, **replay)["passed"]
    # Validate independent re-scans on either side of the change in verdict.
    for rtol in (2e-7, 1e-6):
        result = recheck(saved, atol=kwargs["atol"], rtol=rtol)
        assert (
            result["passed"] == compare(a, b, atol=kwargs["atol"], rtol=rtol)["passed"]
        )
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "shape": saved["reference"]["shape"],
        "witnesses": len(saved["frontier"]["witnesses"]),
        "bytes": len(json.dumps(saved, indent=2, sort_keys=True).encode()) + 1,
        "queries": queries,
        "repeat": repeat,
        "median_seconds": {
            "pointwise": statistics.median(scans),
            "frontier": statistics.median(builds),
            "sweep": statistics.median(sweeps),
            "diff_batch": statistics.median(comparisons),
            "locate": statistics.median(maps),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--queries", type=int, default=1000)
    args = parser.parse_args()
    if min(args.repeat, args.queries) < 1:
        parser.error("repeat and queries must be positive")
    with tempfile.TemporaryDirectory() as work:
        print(json.dumps(run(Path(work), args.repeat, args.queries), indent=2))

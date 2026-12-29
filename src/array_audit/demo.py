"""Reproduce the conservation, heat field and membrane experiments."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from .report import summary
from .suite import audit_suite


def heat_fields(root, shape):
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
    return path_a, path_b


def generate(root):
    """Eight periodic upwind snapshots, in kg/m³, on alternating 1 and 4 m³ cells."""
    volumes = np.tile([1.0, 4.0], 64)
    density = np.ones((8, volumes.size))
    density[0, :16] = 2.0
    for i, previous in enumerate(density[:-1], 1):
        # A half cubic metre crosses each face per step. Dyadic values make
        # this short reference trajectory exactly representable in binary64.
        density[i] = previous + 0.5 * (np.roll(previous, 1) - previous) / volumes

    candidate = density.copy()
    error = np.tile([-1.0, 1.0], 64) * 2.0**-20
    candidate[3] += error
    candidate[4] -= error
    np.save(root / "reference.npy", density)
    np.save(root / "candidate.npy", candidate)
    np.save(root / "volumes.npy", volumes)
    pair = {
        "reference": {"path": "reference.npy"},
        "candidate": {"path": "candidate.npy"},
    }
    policy = {
        "version": 1,
        "cases": [
            {"name": "Cell density", **pair, "atol": 1e-6, "units": "kg/m³"},
            {"name": "Unweighted sum", **pair, "mode": "balance", "per_slice": 0},
            {
                "name": "Mass per step",
                **pair,
                "mode": "balance",
                "weights": {"path": "volumes.npy"},
                "per_slice": 0,
                "atol": 1e-4,
                "units": "kg",
            },
        ],
    }
    path = root / "policy.json"
    path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    return path


def _run(root):
    result = audit_suite(generate(root))
    print(summary(result))
    if result["error_cases"]:
        return 2
    mass = result["cases"][-1]["receipt"]
    if (
        result["failed_cases"] != 1
        or mass["failed_slices"] != 2
        or mass["first_failure"]["index"] != 3
        or mass["first_failure"]["drift"] != {"mantissa": "3", "exponent2": -14}
    ):
        print("Unexpected demo result.", file=sys.stderr)
        return 1
    print("\nExpected failure. The two mass errors cancel when summed over time.")
    return 0


def changed_field(b, receipt):
    """Move one binding binary32 value three representable steps away from the reference."""
    from .frontier import recheck

    witness = recheck(receipt, rtol=3e-7)["binding_witness"]
    if witness is None:
        raise ValueError("the heat experiment produced no active constraint")
    index = tuple(witness["coordinate"])
    # Copy-on-write preserves the original candidate and touches only one page.
    changed = np.load(b, mmap_mode="c")
    direction = np.float32(
        -np.inf if witness["candidate"] < witness["reference"] else np.inf
    )
    for _ in range(3):
        changed[index] = np.nextafter(changed[index], direction)
    return changed


def changed_heat(a, b, receipt):
    from .pointwise import compare

    return compare(
        a,
        changed_field(b, receipt),
        frontier=True,
        atol=receipt["atol"],
        rtol=receipt["rtol"],
    )


def heat_example(root):
    """Build the complete interactive example from local synthetic data."""
    from .dominance import diff
    from .frontier import recheck
    from .pointwise import compare
    from .view import render

    a, b = heat_fields(root, (128, 256, 256))
    receipt = compare(a, b, frontier=True, atol=1.5e-7, rtol=2e-7)
    changed = changed_heat(a, b, receipt)
    for name, result in (("heat", receipt), ("changed", changed)):
        (root / f"{name}.json").write_text(
            json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    (root / "heat.html").write_text(render(receipt, changed) + "\n", encoding="utf-8")
    count = receipt["statistics"]["elements"]
    size = len(receipt["frontier"]["witnesses"])
    print(f"{count:,} pairs, {size} frontier witnesses")
    for rtol in (2e-7, 1e-6):
        print(summary(recheck(receipt, atol=1.5e-7, rtol=rtol)))
    print("\nMove one candidate value three steps farther from the reference.")
    print(summary(diff(receipt, changed)))
    print(f"Open {root / 'heat.html'} locally to explore both runs.")
    return 0


def membrane_fields():
    """Superpose the (3,5) and (5,3) modes of a fixed square membrane."""
    t = np.arange(1, 257, dtype=np.float64) * np.pi / 257
    xy = np.outer(np.sin(3 * t), np.sin(5 * t))
    field = xy + xy.T
    field /= np.max(np.abs(field))
    floating = field.astype(np.float16).astype(np.float64)
    fixed = np.rint(32767 * field).astype(np.int16).astype(np.float64) / 32767
    return field, floating, fixed


def mixed_payload(field, use_fp16):
    """One 16-bit word per sample and a separate packed selector in C order."""
    words = np.rint(32767 * field).astype("<i2").view("<u2")
    words[use_fp16] = field[use_fp16].astype("<f2").view("<u2")
    return words, np.packbits(use_fp16)


def decode_mixed(words, selector):
    """Decode without the reference or either of the original runs."""
    use_fp16 = (
        np.unpackbits(selector, count=words.size).astype(bool).reshape(words.shape)
    )
    decoded = words.view("<i2").astype(np.float64) / 32767
    decoded[use_fp16] = words[use_fp16].view("<f2")
    return decoded


def membrane_example(root):
    """Compare two 16-bit encodings after decoding both to binary64."""
    from .dominance import diff
    from .pointwise import compare
    from .view.location import render_location

    a, b, c = membrane_fields()
    for name, field in (("reference", a), ("fp16", b), ("fixed", c)):
        np.save(root / f"{name}.npy", field)
    baseline, trial = [
        compare(a, field, frontier=True, failure_samples=0) for field in (b, c)
    ]
    result, page = render_location(
        baseline, a, c, mask_path=root / "loss.npy", membrane=True
    )
    mask = np.load(root / "loss.npy", allow_pickle=False)
    words, selector = mixed_payload(a, mask)
    np.save(root / "words.npy", words)
    np.save(root / "selector.npy", selector)
    mixed = decode_mixed(words, selector)
    repaired = compare(a, mixed, frontier=True, failure_samples=0)
    validation = diff(baseline, repaired)
    if not validation["passed"] or not np.array_equal(mixed, np.where(mask, b, c)):
        raise ValueError("the encoded repair did not preserve the baseline")
    for name, record in (("fp16", baseline), ("fixed", trial), ("mixed", repaired)):
        (root / f"{name}.json").write_text(
            json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    for name, sample in (("FP16", b), ("Fixed", c), ("Mixed", mixed)):
        error = np.abs(a - sample)
        print(f"{name:5}  RMS {np.sqrt(np.mean(error**2)):.6g}  peak {error.max():.6g}")
    print(summary(diff(baseline, trial)))
    (root / "map.html").write_text(page + "\n", encoding="utf-8")
    print(summary(result))
    print(
        f"\nRestore FP16 at marked cells. The selector adds {selector.nbytes:,} bytes."
    )
    print(summary(validation))
    print(f"Open {root / 'map.html'} locally to inspect the repair.")
    return 0


def demo_main(argv):
    parser = argparse.ArgumentParser(prog="array-audit demo", description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="keep the inputs and policy in a new directory"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--membrane",
        action="store_true",
        help="compare two 16-bit encodings and map every lost tolerance",
    )
    group.add_argument(
        "--frontier",
        action="store_true",
        help="write two 32 MiB heat fields, JSON and an interactive HTML report",
    )
    args = parser.parse_args(argv)
    if args.membrane and args.out is None:
        parser.error("--membrane needs --out NEW_DIRECTORY to keep the map")
    if args.frontier and args.out is None:
        parser.error("--frontier needs --out NEW_DIRECTORY to keep the report")
    try:
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=False)
            if args.membrane:
                return membrane_example(args.out)
            return heat_example(args.out) if args.frontier else _run(args.out)
        with tempfile.TemporaryDirectory(prefix="array-audit-") as root:
            return _run(Path(root))
    except (OSError, ValueError) as exc:
        print(f"array-audit demo: {exc}", file=sys.stderr)
        return 2

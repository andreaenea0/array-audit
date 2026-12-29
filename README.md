# Array Audit

**Reproducible numerical regression for scientific computing.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

Array Audit checks whether two numerical arrays agree, exactly or to a
specified tolerance, while reading bounded blocks of the data. A JSON receipt
binds the original containers, the logical array bits, the comparison policy
and the location of any regressions.

The purpose is to make numerical verification reproducible across solver
refactors, hardware ports and scientific storage formats.

![Three-panel numerical regression example: analytical heat field, small precision errors and one precisely localized injected regression.](docs/heat-diffusion.svg)

*Central slice of a manufactured heat-equation solution. The injected error
is localized by the actual audit, not by a model-generated illustration.*

## Design

- **Certified numerical decisions.** The exact mathematical predicate
  `|candidate - reference| <= atol + rtol * |reference|` is evaluated using
  outward-rounded intervals and an exact rational fallback for ambiguous
  binary floating-point cases. Integer differences are exact, including
  64-bit limits.
- **Two fingerprints.** Container SHA-256 binds the original data. A separate
  canonical bit fingerprint identifies the decoded array independently of
  storage order, chunking or format.
- **Localization.** Failure coordinates, bounding box, consecutive C-order
  runs, exact/tolerance counts, error bounds and finite ULP distance.
- **Regression contracts.** Named comparisons with independent tolerances,
  variable selectors and rectangular regions in the original index space.
- **Bounded comparison buffers.** Local NPY, HDF5, Zarr and raw NetCDF, with
  no full-array materialization by the comparison engine.

The [numerical method](docs/numerical-method.md) specifies the interval proof,
fingerprint construction and limits. Array Audit does not validate scientific
models, infer coordinate alignment or select tolerances on the user's behalf.

## Installation

Install from this repository (not yet a PyPI publication):

```bash
pip install git+https://github.com/andreaenea0/array-audit.git
array-audit reference.npy candidate.npy --atol 1e-8 --rtol 1e-6 > audit.json
```

All optional scientific formats:

```bash
pip install 'array-audit[all] @ git+https://github.com/andreaenea0/array-audit.git'
```

From a local checkout, use `pip install '.[all]'`.

| Input | Selector | Dependency |
|---|---|---|
| NumPy `.npy` | none | NumPy |
| HDF5 `.h5` / `.hdf5` | dataset path | h5py |
| Zarr v2/v3 local `.zarr` | dataset path or root array | zarr |
| NetCDF `.nc`, classic CDF-1/2 or HDF5-based | raw variable path | SciPy / h5py |

NetCDF comparisons use the stored numeric values. CF scaling, masks, units
and coordinate alignment require explicit handling before comparing physical
quantities. Arrays must have identical shape and dtype, including byte order.

## Use

Cross-format comparison and a region audit:

```bash
array-audit simulation.h5 accelerated.zarr \
  --reference-dataset /results/temperature \
  --candidate-dataset /temperature \
  --atol 5e-7 --rtol 1e-6 --region 0:32,64:128,64:128
```

Python API:

```python
from pathlib import Path
from array_audit import compare

receipt = compare(
    Path("reference.npy"), Path("candidate.npy"),
    atol=1e-8, rtol=1e-6, chunk_elements=262144,
)
assert receipt["passed"], receipt["statistics"]["first_tolerance_mismatch"]
```

For multi-field or region-specific tolerances, save a
[JSON regression contract](docs/usage.md#regression-contracts) and run:

```bash
array-audit suite policy.json > suite-receipt.json
```

Exit status is 0 for pass, 1 for a numerical or shape/dtype mismatch, and 2
for an invalid input or execution error. See the [usage reference](docs/usage.md)
for exact nonfinite semantics, region coordinates and receipt fields.

## Evidence

| Benchmark | Observed result |
|---|---|
| Manufactured 3-D heat solution, 8,388,608 values | All tolerance checks pass; one artificial defect precisely located |
| Public NCEP reanalysis, 3,869,000 packed values | NetCDF → NPY → HDF5/Zarr: exact values and identical logical bit fingerprint; 60 artificial Kelvin regressions localized |
| 33,554,432-element HDF5 field, 128 MiB per array | 96 tolerance failures in both methods; 64.1 MiB peak process RSS for Array Audit versus 693.5 MiB for eager NumPy |

The HDF5 benchmark is a single Linux CPU run. Eager NumPy took 0.62 s and only
counted failures; Array Audit took 1.56 s and also fingerprinted, certified and
localized them. These are measurements of a specified synthetic workload, not
a universal speed claim.

All scripts, source data provenance, exact comparison configurations and
measurement conditions are in [benchmarks](docs/benchmarks.md). The public
reanalysis source is fetched separately; no modified dataset is redistributed.

## Verification

```bash
pip install '.[all]'
python -m unittest -v
```

Tests include independent rational and integer oracles, randomized IEEE bit
patterns, boundary/overflow/subnormal cases, chunk invariance, storage
round-trips, variable selectors, nonfinite values, exact 64-bit integer
differences, regional coordinates and malformed contracts.

The source is MIT licensed. No accuracy or convergence claim is implied by
a passing numerical regression.

See [contributing](CONTRIBUTING.md) for numerical test and reproducibility
standards. For research use, cite the software version and commit using
[CITATION.cff](CITATION.cff).

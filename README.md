# Array Audit

**Numerical regression checks that scale from a NumPy array to a scientific data store.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Formats](https://img.shields.io/badge/formats-NPY%20%7C%20HDF5%20%7C%20Zarr-4b8663.svg)](#data-formats)

Compare two numerical results **without loading both full arrays into memory**.
Get a deterministic, machine-readable receipt of what matched, what failed,
where the first discrepancy occurred and which exact input containers were
audited.

A useful check after changing a simulation solver, porting CPU code to a GPU,
changing storage formats or optimizing a large numerical pipeline.

![Three-panel numerical regression example: analytical heat field, small precision errors and one precisely localized injected regression.](docs/heat-diffusion.svg)

*Actual central slice of the synthetic manufactured-solution example below.*

| Instead of | Array Audit provides |
|---|---|
| A single all-close boolean | Exact and tolerance counts, maximum errors, first mismatching coordinate |
| Copying large datasets into RAM | Bounded-buffer iteration over native files and datasets |
| An undocumented tolerance | A receipt binding the data fingerprints, tolerance and numerical environment |
| Manually interpreting NaN/Inf or large integers | Explicit nonfinite semantics and exact integer differences |

Array Audit is a small practical utility, not a new numerical comparison
algorithm or a proof of physical correctness. Its tolerance follows the
[reference-based closeness convention](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html).

## Quick start

Install from this repository (not a PyPI publication):

```bash
pip install git+https://github.com/andreaenea0/array-audit.git
array-audit reference.npy candidate.npy --atol 1e-8 --rtol 1e-6 > audit.json
```

For a local checkout, `pip install .`; for optional scientific formats:

```bash
pip install '.[all]'
```

### Data formats

| Format | Selector | Dependency |
|---|---|---|
| NumPy `.npy` | none | NumPy |
| HDF5 `.h5` / `.hdf5` | internal dataset path | h5py |
| Zarr `.zarr` local directory, v2/v3 | internal dataset path, or root array | zarr |

Compare across formats without a conversion step:

```bash
array-audit simulation.h5 accelerated.zarr \
  --reference-dataset /results/temperature \
  --candidate-dataset /temperature --atol 5e-7 --rtol 1e-6
```

### Python API

```python
from pathlib import Path
from array_audit import compare

receipt = compare(
    Path("reference.npy"), Path("candidate.npy"),
    atol=1e-8, rtol=1e-6, chunk_elements=262144,
)
assert receipt["passed"], receipt["statistics"]["first_tolerance_mismatch"]
```

### Scientific example: 3-D heat diffusion

Run the manufactured-solution example, using an analytic heat-equation
eigenmode evaluated in two floating-point precisions and stored as float32:

```bash
python examples/heat_diffusion.py --shape 128 256 256 --chunk-elements 262144
```

The example verifies an acceptable numerical difference on the 3-D field,
then injects one known error and checks its exact coordinate. Each array is
32 MiB at the default shape. The data are synthetic with a known physical
solution, not experimental data or a performance comparison against other
tools. In a reference run (Python 3.12.16, NumPy 2.3.5, Linux CPU), all
8,388,608 values passed the stated tolerance, despite a maximum absolute
error of 2.38 × 10⁻⁷; the injected error was the only tolerance failure at
`[64, 128, 128]`. The script prints timings on your hardware. The illustrative figure is generated
by [examples/plot_heat_diffusion.py](examples/plot_heat_diffusion.py) (optional
Matplotlib dependency).

### Tests

```bash
python -m unittest -v
```

The optional HDF5/Zarr cases require `pip install '.[all]'`; otherwise
they are skipped. The direct script invocation remains supported:

```bash
python array_audit.py reference.npy candidate.npy
```

## Defined comparison semantics

- Two selected arrays must have identical shape and dtype (including byte
  order); formats and physical chunking may differ. Supported types are bool,
  real floating point up to 64 bits, and integers up to 64 bits. Complex,
  object, structured, extended floating-point types and NPZ archives are
  rejected. No broadcasting, type promotion between inputs or pickle loading.
  HDF5 selectors must identify local hard-linked datasets; virtual and
  external storage are excluded. Zarr supports local directory stores only.
- Corresponding finite values are exact matches if they compare numerically
  equal. Both signed zeros compare equal; this is **not** a bitwise equality
  test. SHA-256 covers whole NPY or HDF5 files including headers and storage
  representation. For Zarr it binds the sorted relative file names and SHA-256
  of every regular file in the store, with length framing and a versioned
  domain prefix. The selected dataset is stored separately in the receipt.
  These are container fingerprints, not cross-format logical-value hashes.
- For finite pairs, a tolerance match satisfies
  `abs(candidate - reference) <= atol + rtol * abs(reference)`. Both
  tolerances default to zero. This condition is intentionally asymmetric.
  Specify tolerances in the physical units of your observable rather than
  relying on generic defaults.
- Same-sign infinities match. Any other pair involving infinity fails.
  Two NaNs match only with `--equal-nan`. Finite/nonfinite and unequal
  nonfinite pairs never become acceptable by increasing tolerances.
- Integer differences use Python's exact integer arithmetic, even at signed
  and unsigned 64-bit limits. Integer tolerance predicates use exact rational
  representations of the requested binary64 tolerances. The finite floating
  arithmetic is performed in the platform's NumPy `longdouble` precision;
  exact rational predicates resolve overflow cases. In ordinary finite cases
  the convention is the same as NumPy's isclose, but numerical boundary
  rounding may differ because the precision differs.
- Arrays are traversed in logical C order independent of physical storage.
  A mismatch coordinate is a zero-based list in the original shape (an empty
  list for a scalar). Shape or dtype mismatch returns a structured failure
  receipt with no numerical statistics.

### Error statistics

Absolute error is `abs(candidate-reference)`; reference-relative error is
`abs(candidate-reference)/abs(reference)`. Metrics cover **finite pairs**,
including pairs which failed the tolerance. A zero/zero pair contributes
zero relative error; a zero-reference/nonzero-candidate pair has undefined
(infinite) relative error and is counted explicitly. Max relative error is
null when any such pair exists. Nonfinite mismatches are reported
separately. Max errors are null if there are no finite pairs. An unrepresentable
floating error is null with an explicit overflow flag. Integer maximum
absolute differences are exact JSON integers (consumers that coerce JSON
integers to binary64 must account for possible precision loss).

The JSON is strict: no nonstandard NaN or Infinity literals. Input content
digests and the comparison policy are included, as are NumPy and floating
accumulator precision characteristics. Output excludes paths, timestamps,
machine identities, and chunk size, so equivalent chunk sizes produce the
same receipt. File digests distinguish storage order even when numerical
values match.

### Exit codes

| Status | Meaning |
|---:|---|
| 0 | All values pass the tolerance, or an identical empty array |
| 1 | At least one failure, or mismatched shape/dtype; inspect JSON |
| 2 | Invalid input, unsupported data type, argument or I/O error (stderr) |

## Limits and safety

Memory-mapped NPY and bounded rectangular HDF5/Zarr reads avoid
materializing both full arrays. The comparison's temporary buffers scale
with the requested element limit. Storage libraries may decompress or cache
whole on-disk chunks; OS page cache and Zarr file inventories may add memory.
Container hashing performs an additional sequential read of each input
file/store. Local Zarr directories containing symlinks are rejected. The integer comparison uses a Python loop over
mismatches to preserve exact differences, so dense mismatching integer
arrays are slower than a vectorized float comparison. No performance
claim is made beyond bounded-sized buffers.

Inputs must remain immutable for the duration of a run. File identity and modification timestamps (and Zarr file inventories) are
checked to detect obvious concurrent changes; this is not a transactional snapshot or a defence against a
writer deliberately changing data during the run. A receipt says nothing
about whether a tolerance is scientifically justified. It does not establish
algorithmic correctness, numerical convergence, agreement in physical
units, or hardware independence.

Tests include mismatches at chunk boundaries, Fortran storage order,
NaN/infinities, signed zero, int64 and uint64 limits, extreme floats,
subnormals, scalars and empty arrays, shape/dtype mismatch, malformed inputs, CLI exit status, cross-format equivalence, compressed HDF5,
Zarr v2/v3 local stores, selectors and bounded C-order blocks.

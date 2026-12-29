# Array Audit

**Numerical verification for scientific data and simulation results.**

When a solver is refactored, transferred to another architecture or run at
a different precision, its output needs to be checked against a trusted
reference. Comparing every entry is often expensive, and it is not always
the right mathematical test.

Array Audit takes the old and new results, checks the property that must
remain unchanged, and returns a pass/fail decision plus a reproducible
record of the evidence. It works with numerical data larger than available
memory.

## Contents

1. [Overview and inputs/outputs](#overview)
2. [Installation](#installation)
3. [Comparison methods](#comparison-methods): [pointwise](#pointwise-verification), [invariant subspace](#invariant-subspace-verification), [conservation](#conservation-verification)
4. [Usage and integration](#usage-and-integration)
5. [Benchmarks and reproducibility](#benchmarks-and-reproducibility)
6. [Scope and license](#scope-and-license)

## Overview

### Choose the property that matters

| Scientific situation | What must agree | Test |
|---|---|---|
| Port a solver to a different architecture, refactor it, or convert an array to another file format | Values at corresponding indices | [Pointwise verification](#pointwise-verification) |
| Replace an eigensolver when a degenerate cluster permits arbitrary rotations of its eigenvectors | The invariant column space | [Invariant subspace verification](#invariant-subspace-verification) |
| Compare cell masses or other additive quantities after a conservative update | The total, even if individual values change | [Conservation verification](#conservation-verification) |

### Input and output

- **Input:** a reference and a candidate array or dataset, a selected comparison
  mode, and its tolerance. Supported local formats are NumPy, HDF5, Zarr
  and raw NetCDF.
- **Output:** a machine-readable JSON receipt (verdict, numerical discrepancy,
  input fingerprints and comparison policy) plus an exit status suitable for
  automated regression testing. The pointwise mode also localizes failures.

### How it works

<p align="center">
  <img src="docs/workflow.svg" width="100%" alt="Illustrative three-dimensional arrays A and B, magnified corresponding slices Aj and Bj, sequential numerical comparison and JSON receipt.">
</p>

The diagram illustrates corresponding blocks of a three-dimensional field.
The selected algorithm processes the blocks and accumulates its comparison
state; it does not load both entire datasets. The exact block shape and state
depend on the comparison mode. The receipt binds the input containers to
the final verdict.


## Installation

```bash
pip install 'array-audit[all] @ git+https://github.com/andreaenea0/array-audit.git'
```

Python 3.10+ and NumPy are required. The `all` extra adds optional storage
dependencies. No PyPI release is currently published.

A first regression check, using two arrays in NPY format:

```bash
array-audit reference.npy candidate.npy --atol 1e-8 --rtol 1e-6 > audit.json
```

The command exits with status 0 if all values satisfy the tolerance and 1
if any fail. In both cases the JSON records the numerical outcome; the
reference and candidate files are read-only.

## Comparison methods

Each method tests a different property of the same pair of numerical
results. The examples below show why their verdicts need not agree.

### Pointwise verification

Find the entries of a numerical field that violate a prescribed error
tolerance. For reference values $a_i$ and candidate values $b_i$, the test is:

$$ |b_i-a_i| \leq \tau_a+\tau_r|a_i|. $$

The implementation uses outward-rounded intervals and an exact rational
fallback at ambiguous floating-point boundaries. For integer inputs,
differences are computed exactly.

![Reference atmospheric temperature and a deliberately injected localized error in one spatial slice.](docs/pointwise-field.png)

*Public NCEP reanalysis subset, one spatial slice. An artificial 0.1 K
perturbation affects 15 cells in this slice and 60 cells across four time
steps; the unmodified field is shown on the left.*

```bash
array-audit reference.npy candidate.h5 \
  --candidate-dataset /temperature --atol 1e-8 --rtol 1e-6
```

The receipt identifies offending indices, their bounding box, absolute
and relative errors, finite ULP distances and a canonical logical bit
fingerprint independent of supported file formats and storage order.

For the reanalysis example, the receipt contains the following fields
(excerpt from the actual output, with a 0.01 K tolerance):

```json
{
  "passed": false,
  "statistics": {
    "elements": 3869000,
    "tolerance_matches": 3868940,
    "first_tolerance_mismatch": [20, 10, 20]
  },
  "diagnostics": {
    "failed_elements": 60,
    "failure_bounds_inclusive": {
      "min": [20, 10, 20],
      "max": [23, 12, 24]
    }
  }
}
```


### Invariant subspace verification

A degenerate eigenspace is defined by its span, not by the arbitrary basis
returned by a numerical eigensolver. Comparing eigenvectors one by one
can therefore reject a physically equivalent solution.

For full-column-rank matrices $A,B\in\mathbb{C}^{N\times k}$, compare the
orthogonal projectors onto their column spaces:

$$ d(A,B)=\|P_A-P_B\|_2=\sin(\theta_{\max}). $$

<p align="center">
  <img src="docs/subspace-angle.svg" width="82%" alt="Two planes in three-dimensional space intersect along a common line. The principal vectors u and v are perpendicular to that line and form angle theta.">
</p>

*Geometric illustration in three dimensions. The two planes share a line
(one principal angle is zero); the second angle between the orthogonal
principal vectors is the largest principal angle. Identical subspaces have
all principal angles equal to zero.*


A joint tall-skinny QR compresses both matrices into a reduced system.
Principal angles are evaluated there without constructing either
$N\times N$ projector.

![Two analytic and two numerical eigenmodes, with their common normalized projector density plotted in three dimensions.](docs/subspace-modes.png)

*64 × 64 finite-difference Dirichlet Laplacian: analytic sine eigenvectors
and an independent sparse eigensolver basis. The individual modes differ;
the invariant projector density is the same to numerical precision.*

```bash
array-audit subspace reference.npy candidate.npy --max-sin 1e-6
```

| Eigenproblem | Pointwise failures | Largest principal sine | Verdict |
|---|---:|---:|---|
| Same operator, independent solver | 8,192 / 8,192 | 3.02 × 10⁻¹⁴ | PASS |
| Perturbed operator, potential 25x | 8,192 / 8,192 | 0.17827 | FAIL |

Both solutions have eigenproblem residual below 3 × 10⁻¹¹. The dense SciPy
principal-angle oracle agrees with the streamed result within 10⁻¹².
The subspace angle and rank are numerical estimates, not certified bounds.

### Conservation verification

Many simulations store additive physical quantities such as cell mass.
Small errors of the same sign can pass every local check while accumulating
to an unacceptable total error. For equal-shape real arrays the balance test is

$$ \left|\sum_i b_i-\sum_i a_i\right|\leq \tau_a+\tau_r\left|\sum_i a_i\right|. $$

Array Audit accumulates the represented binary floating-point or integer
values exactly, avoiding overflow and loss of precision through cancellation.

![The pointwise errors remain below their threshold but the cumulative sum error exceeds the independent conservation budget.](docs/conservation-balance.png)

*Exactly representable periodic cell-mass update, 4,096 cells. An injected
coherent bias of 2⁻³⁰ per cell passes a local tolerance of 10⁻⁸, but the
total drift of 2⁻¹⁸ exceeds a global budget of 10⁻⁷.*

```bash
array-audit balance mass_before.npy mass_after.zarr \
  --candidate-dataset /mass --atol 1e-7
```

The exact sum, drift and threshold are returned as an integer significand
and binary exponent, allowing lossless interpretation in other software.

## Usage and integration

```python
from pathlib import Path
from array_audit import compare

receipt = compare(
    Path("reference.npy"), Path("candidate.npy"),
    atol=1e-8, rtol=1e-6, chunk_elements=262144,
)
assert receipt["passed"]
```

Named pointwise comparisons, per-field tolerances and rectangular regions
can be defined in a JSON policy:

```bash
array-audit suite policy.json > receipt.json
```

Exit codes: `0` pass, `1` regression, `2` invalid input or execution error.
See [usage and receipt schema](docs/usage.md) for precise semantics, and
[scientific contracts](docs/scientific-contracts.md) for algorithms,
mathematical assumptions and references.

## Benchmarks and reproducibility

### Measured storage performance

On one Linux CPU run, a 33,554,432-element HDF5 comparison with 96 injected
defects used 64.1 MiB peak process memory versus 693.5 MiB for eager NumPy.
The eager baseline only counted errors (0.62 s); Array Audit also
fingerprinted, certified and localized them (1.56 s). These timings are
specific to the measured workload.

### Reproduce

```bash
pip install '.[all,figures]'
python -m unittest -v
python examples/eigenmode_contract.py --out /tmp/array-audit-example
```

The [benchmark documentation](docs/benchmarks.md) includes the data source,
figure-generating commands, exact workloads and independent numerical tests.

## Scope and license

Raw NetCDF comparisons do not infer CF scaling, units or coordinates.
Subspace verification requires a common Euclidean row basis and explicitly
selected cluster; it does not validate eigenvalues. The conservation test
uses an unweighted sum, not an automatic physical integral. A passing audit
is not a proof of model correctness or convergence.

MIT licensed. For academic use, see [citation](CITATION.cff).

# Array Audit

**Numerical verification for scientific data and simulation results.**

Array Audit verifies whether two numerical results agree at a specified
tolerance, even when the data are too large to load into memory. It is
designed for regression testing of scientific software, solver changes,
hardware ports and conversions between storage formats.

## Contents

1. [Overview and inputs/outputs](#overview)
2. [Installation](#installation)
3. [Comparison methods](#comparison-methods): [pointwise](#pointwise-verification), [invariant subspace](#invariant-subspace-verification), [conservation](#conservation-verification)
4. [Usage and integration](#usage-and-integration)
5. [Benchmarks and reproducibility](#benchmarks-and-reproducibility)
6. [Scope and license](#scope-and-license)

## Overview

An elementwise test alone is not always the appropriate criterion: equivalent
eigenvectors may look different, and individually acceptable errors may
accumulate into a violation of conservation. Array Audit implements three
distinct mathematical tests to address these cases.

### Input and output

| Input | Output |
|---|---|
| Reference array or dataset | Pass/fail with explicit comparison policy |
| Candidate array or dataset | Discrepancy measures and failure coordinates where applicable |
| User-defined tolerance or rank threshold | JSON receipt with SHA-256 input fingerprints |

Supported local formats: **NumPy, HDF5, Zarr and raw NetCDF**. The engine
reads bounded blocks rather than materializing the full dataset.

### How it works

<p align="center">
  <img src="docs/workflow.svg" width="100%" alt="Array Audit reads blocks from two datasets, updates the selected numerical comparison state and produces a JSON receipt bound to the input fingerprints.">
</p>

The comparison state depends on the selected test. Input fingerprints bind
the original containers; the data are not combined into a single full-size
in-memory array.


## Installation

```bash
pip install 'array-audit[all] @ git+https://github.com/andreaenea0/array-audit.git'
```

Python 3.10+ and NumPy are required. The `all` extra adds optional storage
dependencies. No PyPI release is currently published.

## Comparison methods

<p align="center">
  <img src="docs/contracts.svg" width="100%" alt="Three separate comparison contracts: pointwise tolerance and failure coordinates, invariant subspace angles, and exact conservation drift.">
</p>

Choose the contract according to what must remain invariant. Each test
can be used independently; the examples below demonstrate why their
verdicts need not agree.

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

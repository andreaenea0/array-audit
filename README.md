# Array Audit

[![CI](https://github.com/andreaenea0/array-audit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/andreaenea0/array-audit/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreaenea0/array-audit/blob/main/examples/tolerance_frontier.ipynb)

**Compare large simulation outputs once. Recheck any absolute and relative tolerances without the arrays.**

[Quick start](#quick-start) · [Comparison methods](#comparison-methods) · [Python and CI](#python-and-ci) · [Numerical guarantees](docs/frontier.md) · [Benchmarks](docs/benchmarks.md)

Two evaluations of the same heat equation at different precisions disagree
at 6,818,081 grid points. Only **15 cells** determine which tolerance pairs
pass across all 8,388,608 values in this run.
Array Audit found those cells during the comparison and saved a 6.1 KiB JSON file.
You can inspect the boundary, find the limiting cell and replay the decision offline.

[![Two queries on the measured heat field. At the same absolute tolerance of 1.5e-7, relative tolerance 2e-7 fails and 1e-6 passes.](docs/frontier.svg)](docs/frontier.md)

**[Download the interactive example](https://github.com/andreaenea0/array-audit/raw/refs/heads/main/docs/heat.html)** · [Inspect the JSON](docs/heat.json) · [Reproduce the experiment](docs/benchmarks.md#tolerance-frontier)

Save `heat.html` and open it locally. Click the plot or type tolerances.
The file contains the limiting values and coordinates. It makes no network requests.
The [notebook](examples/tolerance_frontier.ipynb) walks through the two adjacent
floating-point thresholds that flip the verdict after both arrays have been removed.

## Quick start

Python 3.10+ and NumPy are enough for NPY files and both demos. Install from GitHub.

```bash
python -m pip install git+https://github.com/andreaenea0/array-audit.git
array-audit demo --frontier --out heat
array-audit recheck heat/heat.json --atol 1.5e-7 --rtol 1e-6 --format text
```

The demo creates a new directory with two 32 MiB arrays, the JSON receipt and
`heat/heat.html`. The last command needs only the JSON. Results can vary slightly
with the floating-point math library.

For your own data, put the trusted reference first.

```bash
array-audit old.npy new.npy --atol 1e-8 --rtol 1e-6 --frontier --summary > audit.json
array-audit recheck audit.json --atol 1e-8 --rtol 5e-7 --format html > report.html
```

Exit codes are `0` for a pass, `1` for a regression and `2` for an error.
A regression still writes the report. Use `--format html` on the initial comparison
if you only want the interactive view.

For **HDF5, Zarr and raw NetCDF**, install the optional readers.

```bash
python -m pip install 'array-audit[all] @ git+https://github.com/andreaenea0/array-audit.git'
array-audit old.h5 new.zarr --reference-dataset /T --candidate-dataset /T \
  --allow-mixed-float --atol 1e-5 --summary > temperature.json
```

## Comparison methods

| What should survive a solver change? | Command | Evidence |
|---|---|---|
| [Values at corresponding indices](#pointwise-verification) | `array-audit REF CAND` | Exact tolerance decisions, coordinates, failure bounds and optional tolerance frontier |
| [Mass on a nonuniform grid](#conservation-verification) | `array-audit balance REF CAND` | Exact products and sums, first failed slice and worst finite excess |
| [A cluster of eigenmodes](#invariant-subspace-verification) | `array-audit subspace REF CAND` | Principal angles and rank estimates in a Euclidean or diagonal metric |

### Pointwise verification

For reference $a_i$ and candidate $b_i$, the entire finite field passes at relative
tolerance $r$ if the absolute tolerance reaches

$$ A(r) = \max\left(0,\max_i\left\{ |b_i-a_i| - r |a_i| \right\}\right). $$

Each cell contributes a line. Only lines on the upper envelope can change the
answer. `--frontier` keeps their original coordinates and values. The [derivation
and limits](docs/frontier.md) cover exact arithmetic, ties and the 4,096-witness
limit. A new tolerance query returns a verdict and both minimum thresholds.
A fresh scan is needed to count or locate **all** failures under a new policy.

The ordinary scan also records exact matches, bounds, representative failures,
finite ULP distances for identical floating dtypes, and storage-independent bit
fingerprints. Floating-point comparisons use an interval filter and an exact
fallback near rounding boundaries. See the [numerical method](docs/numerical-method.md).

<details>
<summary>Example · Find a localized error in 3.87 million temperature values</summary>

![NCEP temperature field and a manufactured 0.1 K perturbation.](docs/pointwise-field.png)

In a public NCEP reanalysis subset, an injected 0.1 K error affects 15 cells
per frame over four frames. At 0.01 K tolerance the audit finds 60 failures,
from `[20, 10, 20]` to `[23, 12, 24]` inclusive.
[Data source and reproduction](docs/benchmarks.md#public-scientific-data-storage-round-trip).

</details>

### Conservation verification

Equal and opposite density errors cancel in a sum. When the affected cells have
different volumes, their mass errors can add up. A second cancellation can hide
the problem if you sum over time.

![Eight-step finite-volume example. A pair of unequal cells gains 2.861 mg at step 3. Total drift exceeds the budget at steps 3 and 4.](docs/mass-demo.svg)

```bash
array-audit demo
array-audit balance old.npy new.npy --weights volumes.npy --per-slice 0 --atol 1e-4
```

The demo passes all 1,024 local density checks and all eight unweighted sums.
Two steps exceed the 0.1 g mass budget. Each weighted product and the accumulation
are exact for stored finite values, even if an individual product would overflow
or underflow binary64. [Algorithm and assumptions](docs/scientific-contracts.md#exact-additive-balance).

### Invariant subspace verification

A solver may return a different basis for the same degenerate eigenspace.
In this discrete Laplacian example all 8,192 entries fail a pointwise test.
The largest principal sine is about $3 \times 10^{-14}$ for the same operator
and $0.178$ after a perturbation.

![Analytic and numerical eigenvectors of a Dirichlet Laplacian and the common projector density.](docs/subspace-modes.png)

```bash
array-audit subspace modes-a.npy modes-b.npy --max-sin 1e-6
```

Add `--weights mass-diagonal.npy` for a positive diagonal inner product.
Streaming QR and small SVDs avoid building a dense projector. Angles and ranks
are numerical estimates. [Geometry and validation](docs/scientific-contracts.md#invariant-column-spaces).

## Python and CI

```python
from array_audit import compare, recheck

audit = compare("old.npy", "new.npy", atol=1e-8, rtol=1e-6, frontier=True)
decision = recheck(audit, atol=1e-8, rtol=5e-7)
print(decision["passed"], decision["minimum_atol"], decision["binding_witness"])
```

A single [JSON policy](docs/usage.md#regression-contracts) can combine regional
value checks, integrals and eigenspaces. Use `--summary` for a short log on
stderr or `--format junit` for a test runner.

```bash
array-audit suite policy.json --summary > results.json
array-audit suite policy.json --format junit > results.xml
```

## Cost and scope

On the heat example above, a single comparison took **1.04 s**. Retaining the
frontier took **1.94 s** including the comparison. Replaying **1,000** tolerance
pairs from the in-memory receipt took **0.099 s** in total. These are medians
of three local CPU runs. [Workloads, baselines and caveats](docs/benchmarks.md).

Array Audit reads aligned local arrays in blocks. It hashes whole containers,
so budgeting for I/O includes a separate fingerprint pass. It does not align
meshes, decode CF metadata, choose a physical error budget or prove convergence.
For small in-memory arrays and a single ordinary tolerance check,
[NumPy](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html) is usually enough.

[Usage and formats](docs/usage.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Cite](CITATION.cff) · [MIT license](LICENSE)

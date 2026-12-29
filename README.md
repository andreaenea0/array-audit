# Array Audit

![One space, many bases: analytic and independently computed numerical eigenvectors surrounding their common invariant spectral density.](docs/eigenmode-cover.png)

**Numerical regression at the level where equivalence is defined.**

Two eigensolvers can return entirely different eigenvectors while computing the
same degenerate eigenspace. Conversely, a field can satisfy every pointwise
tolerance while violating a conserved integral.

Array Audit distinguishes these cases with three comparison modes. Each reads
local scientific data in bounded blocks and records the input fingerprints,
comparison policy and numerical result in a JSON receipt.

| Comparison | Mathematical object | Method |
|---|---|---|
| Values | Indexed field | Certified pointwise tolerance; canonical bit fingerprint |
| Subspace | Column space in a common Euclidean basis | Joint tall-skinny QR and principal angles |
| Balance | Unweighted sum of stored cell quantities | Exact binary accumulator and rational threshold |

## A case ordinary array comparison cannot resolve

On a 64 × 64 finite-difference Dirichlet Laplacian, the two modes
`sin(πx)sin(2πy)` and `sin(2πx)sin(πy)` share an eigenvalue. An independent
sparse eigensolver can return a rotated basis. The regression test must compare
the invariant subspace rather than the individual columns.

| Numerical solution | Pointwise failures | Largest principal sine | Subspace verdict |
|---|---:|---:|---|
| Same operator, independent eigensolver | 8,192 / 8,192 | 3.02 × 10⁻¹⁴ | PASS |
| Perturbed operator, potential 25x | 8,192 / 8,192 | 0.17827 | FAIL |

Both solutions have eigenproblem residual below 3 × 10⁻¹¹. The dense SciPy
principal-angle oracle agrees with the streamed result within 10⁻¹².
The thresholds were absolute pointwise 10⁻⁶, relative 10⁻⁵, and maximum
principal sine 10⁻⁶.

A second example is a periodic, exactly representable cell-mass update:
all 4,096 values in a coherently biased result pass a pointwise threshold of
10⁻⁸, but their exact sum drifts by 2⁻¹⁸, exceeding the independently
specified conservation budget of 10⁻⁷.

The cover depicts the measured eigenproblem: two orthonormal bases and their shared projector density. The signed mode fields and invariant density use the computed arrays. Reproduce both experiments with
[`examples/eigenmode_contract.py`](examples/eigenmode_contract.py).
[Mathematical methods and limitations](docs/scientific-contracts.md).

## Installation

Python 3.10+; MIT license. Install from GitHub:

```bash
pip install 'array-audit[all] @ git+https://github.com/andreaenea0/array-audit.git'
```

NumPy is the only required dependency. HDF5, Zarr and classic NetCDF support
are optional. No PyPI release is currently published.

## Usage

```bash
# Indexed numerical field, tolerance relative to the reference.
array-audit reference.npy candidate.npy --atol 1e-8 --rtol 1e-6

# Invariant eigenspace; columns span the chosen degenerate cluster.
array-audit subspace reference.npy candidate.h5 \
  --candidate-dataset /eigenvectors --max-sin 1e-6 --chunk-rows 4096

# Exact unweighted balance, including mixed real dtypes.
array-audit balance mass_before.npy mass_after.zarr \
  --candidate-dataset /mass --atol 1e-7

# Named pointwise comparisons, separate policies and regions.
array-audit suite policy.json
```

The Python API exposes `array_audit.compare`,
`array_audit_contracts.compare_subspace` and
`array_audit_contracts.compare_balance`. See [usage](docs/usage.md) for
variable selectors, region coordinates and structured receipt fields.

Exit codes: 0 pass, 1 regression or numerical rank/shape failure, 2 invalid
input or execution error. Subspace input shape errors are invalid inputs.

## Numerical basis

The pointwise mode uses outward-rounded intervals and exact rational
fallback for ambiguous binary floating-point comparisons. Its bit fingerprint
is canonical across storage order and format. The balance mode computes
exact dyadic sums, including subnormals, integer extremes and cancellation.

The subspace mode compresses both tall matrices through a common orthogonal
factor and evaluates principal angles in the compressed space, including
complex bases. It does not construct an ambient-dimensional projector. Its
angles and rank estimates are floating-point quantities, not certified
bounds. A user must choose the physically meaningful cluster, common row
basis and tolerances.

| Additional benchmark | Observed result |
|---|---|
| Public NCEP reanalysis, 3,869,000 packed values | NetCDF → NPY → HDF5/Zarr: identical logical bit fingerprint; 60 artificial defects located |
| HDF5 field, 33,554,432 elements | Both methods detect 96 defects; peak process RSS 64.1 MiB streamed vs 693.5 MiB eager NumPy |

The HDF5 run is a single Linux CPU measurement: eager NumPy 0.62 s (counts
only), Array Audit 1.56 s (fingerprints, certifies and localizes). Neither is
a universal speed claim. See [benchmark methods](docs/benchmarks.md) and
[pointwise numerical method](docs/numerical-method.md).

## Scope

All inputs are local. Raw NetCDF values are not automatically CF-decoded;
coordinate alignment, physical weights, units, generalized inner products and
model validity remain the caller's responsibility. The balance of an
unweighted sum is meaningful only if the stored values represent the
intended additive quantity. An invariant subspace comparison does not imply
a valid eigenvalue, convergence or physical solution.

## Reproducibility

```bash
pip install '.[all]'
python -m unittest -v
python examples/eigenmode_contract.py --out /tmp/array-audit-example
```

See [contributing](CONTRIBUTING.md) and [citation](CITATION.cff).

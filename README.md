# Array Audit

**Does the new solver still pass every tolerance the old one passed?**

Array Audit compares numerical arrays against a reference and saves the cells
that determine the answer. You can compare two runs, find a regression and
replay it after the original arrays are gone.

[Run in Colab](https://colab.research.google.com/github/andreaenea0/array-audit/blob/main/examples/tolerance_frontier.ipynb) · [Quick start](#quick-start) · [Comparison methods](#comparison-methods) · [Benchmarks](docs/benchmarks.md) · [CLI reference](docs/usage.md)

<p align="center">
<picture>
  <source media="(max-width: 580px) and (prefers-color-scheme: dark)" srcset="docs/figures/workflow-compact-dark.svg">
  <source media="(max-width: 580px)" srcset="docs/figures/workflow-compact.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/workflow-dark.svg">
  <img src="docs/figures/workflow.svg" width="100%" alt="Two heat fields, the distribution of their errors and the tolerances lost when one value moves three floating-point steps. The hatched area lies between the original and changed frontiers.">
</picture>
</p>

In this heat equation experiment, **15 cells out of 8,388,608** determine
the entire tolerance boundary. Move one candidate value three floating-point
steps farther from the reference. The maximum absolute error is unchanged. At the
original tolerances, both runs fail at 7,106 cells with the same first failure.

The hatched region shows what changed. At `rtol=3e-7` and `atol=1.8e-7`,
the original run passes. The new one fails at `[121, 120, 147]`.

**[Download the interactive comparison](https://github.com/andreaenea0/array-audit/raw/refs/heads/main/docs/heat.html)** · [Original JSON](docs/heat.json) · [Changed JSON](docs/changed.json) · [How the experiment works](docs/dominance.md#one-cell-in-a-heat-field)

Open the HTML file locally. Choose *Original policy* and then *Show regression*
to see the verdicts separate. The report works offline.

## Quick start

Install from GitHub with Python 3.10 or later. NumPy is the only required dependency.

```bash
python -m pip install git+https://github.com/andreaenea0/array-audit.git
```

Here is the same problem in three numbers. Both runs have a maximum absolute
error of 4 and a maximum relative error of 2.

```python
import numpy as np
from array_audit import compare, diff, recheck

reference = np.array([1.0, 3.0, 5.0])
old = compare(reference, np.array([3.0, 3.0, 9.0]), frontier=True)
new = compare(reference, np.array([3.0, 6.5, 9.0]), frontier=True)

loss = diff(old, new)["regression"]
print(loss["binding_witness"]["coordinate"])  # [1]
print(loss["replay"])  # {'atol': 1.5, 'rtol': 0.5}

assert recheck(old, **loss["replay"])["passed"]
assert not recheck(new, **loss["replay"])["passed"]
```

The second value has an error of 3.5. Its allowance is only
$1.5 + 0.5 \times 3 = 3$. Both maxima miss that change.

## Compare two releases

```bash
array-audit record reference.npy stable.npy > stable.json
array-audit record reference.npy trial.npy > trial.json
array-audit diff stable.json trial.json --format html > change.html
```

Keep `stable.json` as a CI artifact. Future builds only need the reference
and their own output. `diff` exits **1** if the new run loses any passing
tolerance pair, **0** if it preserves them all and **2** on input or execution
errors. Use `--format junit` for a test runner.

`diff` checks the full nonnegative real tolerance plane with exact arithmetic.
It reports the largest gap and, when available, a verified binary64 example.
A loss may be too narrow to replay at the exact peak.
[Proof, edge cases and output format](docs/dominance.md).

To regenerate the opening experiment, run `array-audit demo --frontier --out heat`
and open `heat/heat.html`. The demo creates two 32 MiB NPY files.

## Comparison methods

### Pointwise verification

For reference $a_i$, candidate $b_i$ and relative tolerance $r$, the minimum
absolute tolerance covering every finite pair is

$$
t_{\min}(r)=\max\left(0,\max_i\bigl(|b_i-a_i|-r|a_i|\bigr)\right).
$$

Each cell contributes a line. Only the upper envelope matters for the verdict.
A saved frontier retains the values and coordinates behind that envelope.

```bash
array-audit old.npy new.npy --atol 1e-8 --rtol 1e-6 --frontier > audit.json
array-audit recheck audit.json --atol 1e-8 --rtol 5e-7 --format text
```

A fresh scan is required to count or locate **all** failures at a new policy.
The frontier stops with an explicit error above 4,096 retained cells.
[Reduction and cost](docs/frontier.md) · [Rounding guarantees](docs/numerical-method.md)

### Conservation verification

A density update can pass every local check while adding mass on a nonuniform
grid. In `array-audit demo`, all 1,024 density checks pass. Two time steps
violate the mass budget and their drifts cancel if you sum over time.

```bash
array-audit balance old.npy new.npy --weights volumes.npy --per-slice 0 --atol 1e-4
```

Products and sums are exact for the stored finite values, even when individual
products would overflow or underflow binary64. [Weighted sums](docs/scientific-contracts.md#exact-additive-balance)

### Invariant subspace verification

A sparse eigensolver can return a different basis for the same degenerate
eigenspace. In this [Dirichlet Laplacian experiment](examples/eigenmode_contract.py),
all 8,192 entries fail a pointwise check.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/modes-dark.svg">
  <img src="docs/figures/modes.svg" width="100%" alt="Two analytic modes, two numerical modes and their common projector diagonal on a square domain.">
</picture>
</p>

The largest principal sine is about $3\times10^{-14}$ for the same operator
and $0.178$ after a perturbation. Array Audit measures the angle between the
full spaces using streaming QR and small SVDs. These are numerical estimates.

```bash
array-audit subspace modes-a.npy modes-b.npy --max-sin 1e-6
```

Use `--weights mass-diagonal.npy` for a positive diagonal inner product.
[Geometry and rank checks](docs/scientific-contracts.md#invariant-column-spaces)

## Python and CI

`compare`, `compare_balance` and `compare_subspace` accept NumPy arrays,
memmaps or file paths. For HDF5, Zarr and raw NetCDF, install the optional readers.

```bash
python -m pip install 'array-audit[all] @ git+https://github.com/andreaenea0/array-audit.git'
array-audit suite policy.json --format junit > results.xml
```

A [JSON policy](docs/usage.md#regression-contracts) can combine regional checks,
weighted integrals and eigenspaces. Inputs must use aligned coordinates and
consistent units. Choose physical error budgets independently of the observed
errors. Saved frontiers disclose real values and positions.

[Tests](https://github.com/andreaenea0/array-audit/actions/workflows/ci.yml) · [Figure sources](docs/benchmarks.md#rebuild-the-figures) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Cite](CITATION.cff) · [MIT license](LICENSE)

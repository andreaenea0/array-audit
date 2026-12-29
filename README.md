# Array Audit

**Which cells break a tolerance your previous release passed?**

Array Audit checks a numerical change against **every** absolute and relative
tolerance pair the old run passed. Keep a small JSON baseline, map the losses
back to the array and replay a failing case in CI.

**[Try the live demo](https://andreaenea0.github.io/array-audit/)** · [Quick start](#quick-start) · [Comparison methods](#comparison-methods) · [Benchmarks](docs/benchmarks.md) · [CLI](docs/usage.md)

## Two ways to store a wave

A change from FP16 to scaled int16 keeps the same 16 bits per sample.
On this standing wave, **RMS error drops by a factor of 8 and peak error
by a factor of 16**. Which users would still see a regression?

<p align="center">
<a href="https://andreaenea0.github.io/array-audit/">
<picture>
  <source media="(max-width: 580px) and (prefers-color-scheme: dark)" srcset="docs/figures/membrane-compact-dark.svg">
  <source media="(max-width: 580px)" srcset="docs/figures/membrane-compact.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/membrane-dark.svg">
  <img src="docs/figures/membrane.svg" width="100%" alt="A vibrating membrane, a scatter plot of fixed-point error versus amplitude, and a map of the 2,060 cells above the FP16 limit. The line links the error at row 64, column 3 to its position near a node.">
</picture>
</a>
</p>

Follow cell `[64, 3]`. It sits near a zero of the wave, where fixed spacing is
too coarse. At `rtol=0.0005` and `atol=1e-7`, FP16 passes everywhere. Scaled
int16 fails at **1,964 cells**. Across all previously passing pairs, **2,060**
distinct cells can fail.

**Keep FP16 at just those 2,060 cells.** The mixed field recovers every passing
pair and retains an 8.26-fold reduction in RMS error. It uses 17 bits per sample
including a one-bit selector. With these two encodings, changing any fewer
cells leaves a failure.

[Open the map](https://andreaenea0.github.io/array-audit/), select a cell and choose **Apply repair** to see
its error move below the blue line. [Proof and limits](docs/localization.md) · [Offline HTML](https://github.com/andreaenea0/array-audit/raw/refs/heads/main/docs/index.html)

## Quick start

Python 3.10+ and NumPy are enough. Run the entire experiment locally.

```bash
python -m pip install git+https://github.com/andreaenea0/array-audit.git
array-audit demo --membrane --out wave
```

Open `wave/map.html`. The directory also contains the decoded fields, three
JSON reports, the full boolean mask and the packed mixed encoding.

### Try it on your own data

```bash
array-audit record reference.npy stable.npy > stable.json
array-audit locate stable.json reference.npy trial.npy --mask loss.npy --format text
```

The second command needs only the JSON baseline, the reference and the new
output. It exits **0** if every previously passing pair still passes, **1** on
a regression and **2** on invalid input or execution errors. Use `--format junit`
in CI. For a 2-D field, `--format html > map.html` builds the same linked plots
as the demo, with up to 16,384 affected cells.

### Smallest repair in Python

Both runs below have a maximum absolute error of 4 and a maximum relative
error of 2. Only the middle value changes.

```python
import numpy as np
from array_audit import compare, diff, locate

ref = np.array([1.0, 3.0, 5.0])
old = np.array([3.0, 3.0, 9.0])
new = np.array([3.0, 6.5, 9.0])

baseline = compare(ref, old, frontier=True)
report, mask = locate(baseline, ref, new, return_mask=True)
print(mask.tolist())  # [False, True, False]
print(report["diagnostics"]["first_failures"][0]["certificate"])
# {'atol': '3/2', 'rtol': '1/2', 'excess': '1/2'}

repaired = np.where(mask, old, new)
assert diff(baseline, compare(ref, repaired, frontier=True))["passed"]
```

The second value has an error of 3.5. Its allowance is
$1.5 + 0.5 \times 3 = 3$. Both maxima miss that change.
The mask identifies the affected position. For coupled simulations, verify
the repaired field against its physical constraints before using it.

## When the arrays are gone

Save two reports against the same reference. `diff` compares their complete
tolerance boundaries and finds the largest loss and gain. When a distinguishing
binary64 pair is available near the maximum, it checks that pair and returns it
for replay.

```bash
array-audit record reference.npy trial.npy > trial.json
array-audit diff stable.json trial.json --format html > change.html
```

<p align="center">
<a href="https://andreaenea0.github.io/array-audit/heat.html">
<picture>
  <source media="(max-width: 580px) and (prefers-color-scheme: dark)" srcset="docs/figures/workflow-compact-dark.svg">
  <source media="(max-width: 580px)" srcset="docs/figures/workflow-compact.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/workflow-dark.svg">
  <img src="docs/figures/workflow.svg" width="100%" alt="Two heat fields, the distribution of their errors and the tolerances lost when one value moves three floating-point steps. The hatched area lies between the original and changed frontiers.">
</picture>
</a>
</p>

In this heat equation experiment, **15 cells out of 8,388,608** determine the
entire tolerance boundary. Moving one value three floating-point steps changes
neither the maximum error nor the 7,106 failures at the original policy.
The hatched region reveals the lost tolerances.

[Open in Colab](https://colab.research.google.com/github/andreaenea0/array-audit/blob/main/examples/tolerance_frontier.ipynb) · [Explore the two runs](https://andreaenea0.github.io/array-audit/heat.html) · [Reproduce the experiment](docs/dominance.md#one-cell-in-a-heat-field)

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

Use a fresh scan to count all failures at a new policy. [`locate`](docs/localization.md)
finds the union of losses across all baseline policies in one scan.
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

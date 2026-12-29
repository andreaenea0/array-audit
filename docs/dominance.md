# Which tolerances did a solver change break?

Treat a numerical release as a set of promises. A user who ran the old
solver with a passing pair of tolerances might reasonably expect the new
solver to pass with the same pair. Different users can have different budgets.

`array-audit diff` checks whether the new run preserves **every** passing
pair. Use it when that is the compatibility guarantee you want. If your
application has a single approved budget, use a pointwise check at that
budget. Both approaches require a trusted reference.

If you still have the reference and the trial output, [`locate`](localization.md)
returns every position that can break a passing pair. The two saved frontiers
alone cannot reconstruct that set.

## One cell in a heat field

[Compare the two tolerance frontiers in your browser](https://andreaenea0.github.io/array-audit/heat.html).

The [heat example](../src/array_audit/demo.py) evaluates a solution of
the heat equation on a unit cube with zero boundary conditions,

$$
u(x,y,z,t)=\sin(\pi x)\sin(\pi y)\sin(\pi z)\exp(-3\pi^2t),
\qquad t=0.01.
$$

The reference evaluates the mode in binary64 before storing binary32.
The baseline uses binary32 operations. For the second run, choose the
cell that sets the threshold at $r=3\times10^{-7}$. Move its candidate
value three binary32 steps away from the reference with `numpy.nextafter`.
This controlled edit lives in a copy-on-write view. The baseline file
stays intact.

<picture>
  <source media="(max-width: 580px) and (prefers-color-scheme: dark)" srcset="figures/workflow-compact-dark.svg">
  <source media="(max-width: 580px)" srcset="figures/workflow-compact.svg">
  <source media="(prefers-color-scheme: dark)" srcset="figures/workflow-dark.svg">
  <img src="figures/workflow.svg" alt="The same cell in two 3D fields becomes an error constraint. Moving that constraint creates a strip of lost tolerance pairs.">
</picture>

The left panel shows sections through the selected cell. The center panel
bins every pair by reference magnitude and absolute error. Darker bins
contain more pairs on a logarithmic scale. The blue outline connects the
retained upper hull vertices. The two markers on the right show the minimum
absolute tolerance before and after the edit, at the same relative tolerance.
The hatched region contains policies accepted only by the baseline.

| Quantity | [Baseline](heat.json) | [Edited run](changed.json) |
|---|---:|---:|
| Compared cells | 8,388,608 | 8,388,608 |
| Maximum absolute error | $2^{-22}$ | $2^{-22}$ |
| First failure at the original policy | `[78, 189, 223]` | `[78, 189, 223]` |
| Failures at the original policy | 7,106 | 7,106 |
| Value at `[121, 120, 147]` | `0.10636525601148605` | `0.10636523365974426` |
| Minimum `atol` at `rtol=3e-7` | `1.692560389637947e-7` | `1.916077807545662e-7` |

The original policy uses `atol=1.5e-7` and `rtol=2e-7`. Every field of
the two JSON `statistics` objects agrees. The maximum absolute increase
in the required tolerance is exactly $3/134217728$. The changed value
causing it lies outside the first eight failure samples.

Try these commands from a checkout. The first and third deliberately return
status 1. No NPY files are needed.

```bash
array-audit diff docs/heat.json docs/changed.json --format text
array-audit recheck docs/heat.json --rtol 3e-7 --atol 1.8e-7 --format text
array-audit recheck docs/changed.json --rtol 3e-7 --atol 1.8e-7 --format text
```

Regenerate everything with `array-audit demo --frontier --out heat`. The
binding index can change with the math library. The [notebook](../examples/tolerance_frontier.ipynb)
removes both arrays before comparing the saved evidence.

## What the result means

For each run, let $F(r)$ denote the least nonnegative absolute tolerance
covering every finite pair at relative tolerance $r$. The [frontier
construction](frontier.md) represents $F$ exactly as an upper envelope.

| `relation` | Condition on the new frontier | Exit |
|---|---|---:|
| `equal` | Identical everywhere | 0 |
| `improved` | Never higher, lower somewhere | 0 |
| `regressed` | Never lower, higher somewhere | 1 |
| `crossed` | Higher somewhere and lower elsewhere | 1 |

A positive `regression` measures the greatest increase in required absolute
tolerance. An `improvement` measures the reverse. Either field is null if
its direction has no positive gap. Each change includes the following.

- `rtol` is the first relative tolerance attaining the maximum gap.
- `lower_atol` and `higher_atol` are the two minimum absolute tolerances there.
  For a regression the higher one belongs to the new run. For an improvement
  it belongs to the baseline.
- `gap` is the difference. These four quantities are rational strings,
  readable with `fractions.Fraction` even for very large or very small values.
- `binding_witness` identifies an active constraint from the higher curve.
- `replay` is a verified pair of binary64 numbers, or null. For a regression,
  passing `**replay` to `recheck` makes the baseline pass and the new run fail.

The comparison requires matching logical reference bits, full shape, region,
NaN policy and mixed-precision setting. The two original tolerance pairs,
file formats and chunk sizes may differ. Inputs with unmatched nonfinite
values are rejected because no finite tolerance can repair them. Use a
pointwise report to investigate those values. As with all receipts, verify
provenance and physical units before comparing.

## Why a finite sweep is sufficient

Write $F$ for the baseline frontier and $G$ for the new one. We seek

$$
\Delta_{+}=\max_{r\geq 0}\max(0,G(r)-F(r)).
$$

Between adjacent knots of $F$, the function $F$ is affine and $G$ is convex.
Their difference $G-F$ is convex there and takes its maximum at an endpoint.
After the final knot, $F$ is constant and $G$ cannot increase. Consequently
it suffices to visit zero and every knot of $F$. Swap the runs for the
reverse gap.

The slopes of each envelope are already ordered. A pointer into the other
envelope only advances, so the two sweeps take $O(h_F+h_G)$ rational operations
for $h_F$ and $h_G$ retained constraints. Integer sizes affect the cost of
each operation. The [independent oracle](../tests/test_dominance.py) checks
small inputs at **all** intersections of the original lines, including zero,
without using the hull or sweep.

### Real tolerances and binary64 replay

A passing `diff` covers the whole nonnegative real quadrant and therefore
every finite binary64 policy. For a loss, the exact maximizing tolerance may
lie between adjacent binary64 numbers. The implementation tries its upper
and lower binary64 neighbors, or the largest finite number if necessary.
For each, it rounds the lower threshold upward and checks both runs.
A null `replay` means this local search found no separating binary64 pair.
There may be a replay elsewhere.

An unchanged frontier does not imply identical arrays. Errors below the upper
envelope can change freely. A pointwise receipt, its logical hashes and
separate physical invariants answer different questions.

[Implementation](../src/array_audit/dominance.py) · [Measured costs](benchmarks.md#tolerance-frontier) · [Reporting formats](usage.md)

# Which cells need more precision?

A global regression tells you that some previously acceptable tolerance
pair now fails. `locate` finds **every position** that can cause such a
failure. The old candidate may already be gone. You need its saved frontier,
the reference and the new candidate.

## A storage decision

[Try the experiment in your browser](https://andreaenea0.github.io/array-audit/) or [run it on your own data](#use-your-own-fields).

Store a standing wave on a square membrane with fixed edges. On the 256 × 256
interior grid, evaluate

$$
u(x,y)=C\left[\sin(3\pi x)\sin(5\pi y)+\sin(5\pi x)\sin(3\pi y)\right],
\qquad x,y\in\{1/257,\ldots,256/257\}.
$$

Choose $C$ so the maximum sampled magnitude is one. The binary64 samples
serve as the reference. Round them to binary16 for the baseline. For the
trial, round $32767u$ to the nearest integer, breaking ties to even, then
divide by 32767. Decode both representations to binary64 before comparing.
The trial uses a uniform step, which can be too coarse near a node.

<picture>
  <source media="(max-width: 580px) and (prefers-color-scheme: dark)" srcset="figures/membrane-compact-dark.svg">
  <source media="(max-width: 580px)" srcset="figures/membrane-compact.svg">
  <source media="(prefers-color-scheme: dark)" srcset="figures/membrane-dark.svg">
  <img src="figures/membrane.svg" width="100%" alt="A single fixed-point error above the baseline allowance is linked to its position on the membrane.">
</picture>

The center panel zooms in on magnitudes below 0.04. A dot above the blue
curve violates at least one pair that passed everywhere in the FP16 field.
Symmetric samples can overlap in this plot. The right panel marks the actual
grid positions. Markers are enlarged for legibility.

| Comparison on this field | Count |
|---|---:|
| Larger absolute error than the old value at that position | 10,940 |
| Fails at `rtol=0.0005` and `atol=1e-7`, which FP16 passes | 1,964 |
| Fails for at least one previously passing pair | 2,060 |

At `[64, 3]` the magnitude is roughly 0.029221. The second row allows
$1.4711\times10^{-5}$ error there. FP16 incurs $6.0730\times10^{-7}$ and
the trial incurs $1.4975\times10^{-5}$. The trial violates this policy by
about $2.64\times 10^{-7}$.

## A minimal repair

Suppose each output position can independently keep the trial value or
revert to its baseline value. A marked position **must** change, since its
own failing pair still fails regardless of changes elsewhere. Reverting all
marked positions **suffices**, since baseline values satisfy every previously
passing pair and unmarked values already do. This proves minimality for
these choices. Two different positions can require different policies to
expose their failures.

The [experiment](../src/array_audit/demo.py) writes a real mixed payload,
decodes it and checks the resulting field with [`diff`](dominance.md).
Each sample has a 16-bit word. A separate bit selects its interpretation.

| Encoding | Payload per sample | RMS error | Peak absolute error | Preserves all FP16 policies |
|---|---:|---:|---:|---|
| FP16 | 16 bits | 7.10885e-5 | 2.44106e-4 | Yes |
| Scaled int16 | 16 bits | 8.81968e-6 | 1.52562e-5 | No |
| Mixed | 17 bits | 8.61097e-6 | 1.52562e-5 | Yes |

`words.npy` contains 131,072 payload bytes. `selector.npy` holds 8,192
bytes packed in C order, most significant bit first. These figures exclude
NPY headers. The mixed representation costs 6.25% more raw space than either
original. The selector is field-specific. The same mask carries no guarantee
on the next snapshot. Replacing values inside a coupled solver can change
conservation laws, derivatives or eigenvectors. Recheck those constraints
[separately](scientific-contracts.md).

```bash
array-audit demo --membrane --out wave
array-audit diff wave/fp16.json wave/mixed.json --format text
```

Open `wave/map.html`, choose **One pair** and try **Play sweep**. The slider
tracks the smallest passing binary64 absolute tolerance at each relative
tolerance. Choose **All losses** for the full, continuous result. **Replay
this cell** tries the nearest binary64 relative tolerances around the exact
limiting slope and verifies the policy. Some exact gaps are too narrow for
that replay. **Apply repair** shows the stored FP16 values for the marked
positions. Only this experiment supplies that third view.

## Use your own fields

```bash
array-audit record reference.npy stable.npy > stable.json
array-audit locate stable.json reference.npy trial.npy --mask loss.npy --format html > map.html
```

Save the baseline from a trusted run. `locate` inherits its region,
`equal_nan` and mixed-float settings. Matching infinities of the same sign
are allowed. Resolve unmatched nonfinite values first. Both inputs must
cover the original shape. Array Audit checks the logical bits of the
reference in the saved region, including dtype, signed zeros and NaN
payloads, independently of storage order or file format.

- **JSON** includes bounds, consecutive C-order runs and the first eight
  samples by default. Each sample has an exact certificate with fractional
  `atol`, `rtol` and positive `excess`. Use `--failure-samples 0` to omit them.
- **NPY** writes a boolean mask for any supported dimension. For a regional
  check, mask indices start at zero and JSON coordinates retain their source
  offsets. Choose a new destination outside the input stores. The writer
  uses a temporary file and a hard link on the same filesystem to avoid
  overwrites and partial results.
- **HTML** supports nonempty 2-D fields with at most 16,384 affected cells.
  Larger maps return exit 2 with instructions to use the NPY path instead.
  The file embeds all marked coordinates and values, the baseline constraints
  and a quantized reference sample up to 129 × 129 for contour lines. Treat
  it as data when sharing. Only the background and plotted positions are
  approximate. The browser checks the stored residuals with integer arithmetic.
- **CI** can use `--format junit` or `--format text`. Exit 0 preserves all
  baseline policies, 1 means at least one loss and 2 means invalid input or
  an execution error. Retain the output artifact even when the check fails.

For NumPy users, `locate(baseline, ref, trial)` returns the summary.
`return_mask=True` also returns an independent boolean array. Use
`mask_path="loss.npy"` to stream the mask to disk. A fixed tolerance policy
and the union over all previously passing policies answer different
questions. Use [pointwise comparison](usage.md) for a single prescribed budget.

## Why one pass is enough

Write $x_i=|a_i|$ for each reference magnitude and $d_i$ for the baseline
absolute error. With $r$ the relative tolerance, the smallest permissible
absolute tolerance is

$$
F(r)=\max\left(0,\max_i(d_i-rx_i)\right).
$$

For a trial cell of magnitude $x$, the least error allowance across the
entire accepted set is

$$
H(x)=\min_{r\geq 0}\left[F(r)+rx\right].
$$

The cell loses a policy exactly when its trial error exceeds $H(x)$.
Equality passes. To evaluate $H$, take the saved [frontier](frontier.md)
vertices in order of increasing magnitude. Prepend the origin if there is
no vertex at zero. Connect consecutive vertices and extend the final
height horizontally. An empty frontier gives $H=0$.

To see why, every accepted line $t+rx$ lies above both endpoints of each
segment and therefore above their chord. The slopes of the retained chords
are positive and decreasing, so the line through either adjacent pair lies
above every other vertex too. It is an accepted line and realizes the bound.
On the final ray take $r=0$. Each active chord thus gives a certificate
without sweeping a grid of tolerance values.

For $n$ cells, $k$ stored vertices and block size $B$, the scan takes
$O(n\log(k+1)+k)$ operations and $O(B+k)$ working storage apart from output
and input fingerprints. There is no trial hull. Floating-point comparisons
use outward intervals and exact integer ratios near a boundary. Integers
take the exact path throughout. This assumes ordinary IEEE binary64
operations with gradual underflow. The [tests](../tests/test_localization.py)
enumerate intersections of unreduced lines independently and check each
sample certificate against all original constraints.

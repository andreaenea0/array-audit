# Exact tolerance frontiers

Suppose an expensive simulation has finished, its outputs have moved to cold
storage, and a reviewer wants to check a different pair of tolerances. An
absolute maximum and a relative maximum generally come from different cells.
Neither tells the reviewer how the two terms interact.

```bash
array-audit old.npy new.npy --frontier --atol 1e-8 --rtol 1e-6 > audit.json
array-audit recheck audit.json --atol 5e-9 --rtol 1e-6
array-audit recheck audit.json --atol 5e-9 --rtol 1e-6 --format html > audit.html
```

The latter two commands read only the receipt. Each tolerance defaults to zero
when omitted. Only the tolerance pair changes. The reference direction, region,
dtype policy, NaN handling and compared cells stay fixed.

## Try a measured case without input arrays

After installing Array Audit, run these from the repository root.

```bash
array-audit recheck docs/heat.json --atol 1.5e-7 --rtol 2e-7 --format text
array-audit recheck docs/heat.json --atol 1.5e-7 --rtol 1e-6 --format text
```

The first command intentionally exits 1. The second exits 0. Both use the same reference and candidate.

| Query | Relative tolerance | Smallest passing binary64 absolute tolerance | Limiting coordinate |
|---|---:|---:|---|
| A | `2e-7` | `1.7989258468151094e-7` | `[121, 120, 147]` |
| B | `1e-6` | `1.3498540222644808e-7` | `[125, 136, 136]` |

The binding cell sets the absolute tolerance floor. It can differ from both
the first failure and the largest absolute error. It may also be reported for a
passing policy.

To compare **two** candidate runs across all policies in one test,
use [frontier dominance](dominance.md). The same exact vertices drive both
operations.

## Why discarding a cell is safe

For each finite, unequal pair write $x_i=|a_i|$ and $d_i=|b_i-a_i|$.
Every passing policy $(r,t)$ lies above every line $t=d_i-rx_i$.

$$
t \ge A(r) = \max\left(0,\max_i(d_i-rx_i)\right), \qquad r,t\ge0.
$$

This is a piecewise linear, convex, nonincreasing function. Geometrically it is
the support function of the points $(x_i,d_i)$ and the origin, evaluated in
the direction $(-r,1)$. Two reductions are sufficient.

1. If $x_i \le x_j$ and $d_i \ge d_j$, cell $j$ can never require a higher
   threshold than cell $i$. Keep only increasing errors in increasing $x$.
2. If a middle point lies on or below a chord joining two others, its linear
   functional cannot exceed the larger endpoint value. Pop middle points until
   successive chord slopes decrease strictly. Including the origin handles the
   zero floor.

The remaining coordinates are vertices on the upper hull. The envelope of a
union is the maximum of the envelopes. A block can therefore be reduced before
merging its vertices into the running hull. The merge favors the earliest
logical C-order cell among duplicate constraints. At an exact intersection the
smaller $x$ wins. If the floor is zero, `binding_witness` is null.

## Arithmetic and cost

- The floating prefilter orders absolute reference values and uses a running
  maximum of rounded absolute differences. Round-to-nearest is monotone. A
  strictly smaller rounded difference cannot be the larger exact difference.
  Equal rounded values require care, including overflow to the same infinity.
  The implementation only discards tied differences early when both subtractions
  are known to be exact, using zero operands or Sterbenz's lemma. Otherwise it
  examines the exact values. Integer difference magnitudes fit in uint64.
- Finite values are converted to integer multiples of $2^{-1074}$. Exact signed
  products of differences determine chord orientation. The final comparison
  uses units of $2^{-2148}$, including the relative tolerance product. This
  avoids both rounded line intersections and overflowing intermediate products.
- `minimum_atol` holds `rtol` fixed. `minimum_rtol` holds `atol` fixed and
  maximizes $(d_i-t)/x_i$ with a zero floor. A zero reference with $d_i>t$
  prevents any finite relative tolerance from working. Each attainable
  minimum is rounded **up** to binary64. Null indicates no finite binary64
  value can pass. Persisted nonfinite mismatches always fail both queries.
- For a block of $B$ elements with $M$ finite unequal pairs and a retained hull
  of size $H$, the extra work is $O(M\log M+H)$ per nonempty update and
  $O(B+H)$ memory. A query scans $H$ witnesses. The optional frontier stops
  with an error if a merged hull exceeds 4,096 witnesses at any block boundary.
  A strictly concave error profile can require one witness per cell. There
  is no silent truncation. Block size can affect when the guard is reached.
  Ordinary comparisons have no such guard.

## Interpretation and handling

- New thresholds recover the all-pass decision. Mismatch counts, samples and
  bounds in the original receipt describe the original thresholds only.
  Recompute those statistics from the inputs when you change policy.
- A frontier contains actual values and absolute coordinates even with
  `--failure-samples 0`. Treat the JSON and HTML as data extracts. A checksum
  catches accidental changes to the evidence. It does not authenticate the
  producer or prove no witness was omitted by an untrusted party.
- The standalone HTML uses JavaScript BigInt for the decision and minimum
  thresholds. The SVG is a rounded display window on finite constraints.
  Typed inputs can exceed that window. Nonfinite mismatches take precedence.
- Choose acceptance criteria independently of the observed errors. The boundary
  tells you what the output satisfies, not what your application can tolerate.

See the [streaming reducer](../src/array_audit/frontier.py), [browser arithmetic](../src/array_audit/view/frontier.js),
[brute-force rational tests](../tests/test_frontier.py) and [benchmark](benchmarks.md#tolerance-frontier).

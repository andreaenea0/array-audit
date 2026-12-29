# Scientific comparison contracts

A local tolerance can hide a coherent mass drift. A change of basis can break
a pointwise test while preserving the physical eigenspace. Specify the
properties that should survive a solver change independently.

## Invariant column spaces

For full-column-rank $A,B\in\mathbb C^{N\times k}$ in the same row basis, let
$D=I$ or $D=\operatorname{diag}(w_i)$ with strictly positive real weights.
Use the inner product $u^*Dv$. The map $u\mapsto D^{1/2}u$ is an isometry to
Euclidean space. We compute ordinary principal angles between the columns of
$D^{1/2}A$ and $D^{1/2}B$. A mass-lumped finite-element basis is one application.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/modes-dark.svg">
  <img src="figures/modes.svg" alt="The analytic and computed basis functions differ while their projector diagonals agree.">
</picture>

In the [Dirichlet experiment](../examples/eigenmode_contract.py), the sum of
squared amplitudes is the diagonal of the projector. A change of orthonormal
basis preserves it. Equal diagonals alone cannot establish equal spans.
The test uses the full column spaces.

For the Euclidean projectors onto the transformed spans, the spectral norm of
their difference is the largest principal sine. The Frobenius norm is the
square root of twice the sum of squared principal sines. Both are invariant
in exact arithmetic under invertible changes of each column basis, including
complex phases.

A joint sequential tall-skinny QR factors the transformed pair as a single
matrix. Each step stacks a row block under the retained $R$. In exact arithmetic
the same isometry maps both reduced operands back to the original row space.
SVDs of the two $k$-column blocks of $R$ yield orthonormal bases $U,V$ in at
most $2k$ rows. The singular values of $V-U(U^*V)$ give the principal sines.
This avoids cancellation from subtracting a squared cosine near one.
The singular values of $U^*V$ supply the cosines in reverse order.

The implementation separates the mantissa and exponent of each square-root
weight. It scales rows by powers of two before multiplying by the mantissa
and rescales each retained operand when a larger block arrives. This avoids
forming unscaled products that might overflow or underflow. One common
power of two per operand preserves the span. Components below the working
dynamic range can still be lost.

For example, consider the two columns $(1,0)^T$ and $(1,10^{-4})^T$.
Their Euclidean principal sine is about $10^{-4}$. With weights $(1,10^8)$
the transformed columns become $(1,0)^T$ and $(1,1)^T$. The sine is now
$1/\sqrt{2}$. The [metric tests](../tests/test_weighted_subspace.py) check
this case and compare complex bases to an independently transformed dense SciPy solve.

Working buffers scale as $O((b+k)k)$ for $b$ rows per block. The angles and rank
are floating-point estimates. A singular value must exceed the specified
fraction of the largest singular value after weighting to count toward rank.
An ill-conditioned basis can make angles inaccurate even above the threshold.
There is no automatic cluster selection, eigenvalue comparison or general
dense mass matrix support.

### References

- Knyazev and Argentati, [Principal angles in a positive definite inner product](https://doi.org/10.1137/S1064827500377332).
- Demmel et al., [Communication-optimal parallel and sequential QR and LU factorizations](https://doi.org/10.1137/080731992).
- [SciPy dense subspace angles](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html).

## Exact additive balance

For a single field or each specified slice, the user supplies a common
nonnegative weight at every cell. Omit weights for an ordinary sum.

$$
S_A=\sum_i w_i a_i,\qquad S_B=\sum_i w_i b_i,\qquad
|S_B-S_A|\leq t + r|S_A|.
$$

The products, sums, drift and threshold are exact for the stored real binary
values and the parsed binary64 tolerances. Multiplying the arrays first in
floating point can already destroy the information needed for this test.

For $e=2^{-52}$, take $a=(0,0)$, $b=(1+e,-1)$ and $w=(1-e,1)$. The exact
drift is $-2^{-104}$. Ordinary binary64 multiplication rounds the first product
to 1, leaving a computed sum of zero. Even an exact sum of those rounded
products misses the drift.

### How the accumulator works

1. Every finite binary64 value is an integer multiple of $2^{-1074}$.
   Convert binary16 and binary32 exactly and unpack sign, significand and
   exponent. Integer inputs retain all 64 bits. Split magnitudes into two
   base-$2^{32}$ limbs.
2. For a weighted product use four unsigned 32-by-32 multiplications with
   explicit carries. Each intermediate product plus one carry is smaller
   than $2^{64}$. All four result limbs are retained. The exponent shifts
   add, giving a common quantum of $2^{-2148}$ for weighted sums.
3. Group each signed limb by exponent in blocks of at most $2^{20}$ cells.
   Every integer bin partial sum has magnitude less than $2^{52}$. Binary64
   additions of these integer limbs are exact. Recombine the bins using
   arbitrary-precision integers and compare to the rational budget.
4. Serialize a nonzero result as an odd signed decimal integer mantissa and a
   binary exponent. Zero is encoded as mantissa `"0"` and exponent 0.

Negative or nonfinite weights and all-zero integration domains are rejected.
Nonfinite field entries make the corresponding sum undefined. Summation cannot
recover precision lost before the values were written. The same quadrature
must be appropriate for both fields. Changing meshes or source terms require
a separate physical model.

Exact accumulators have a long history. See Neal,
[Fast exact summation using small and large superaccumulators](https://arxiv.org/abs/1505.05571).
The [implementation](../src/array_audit/balance.py) combines vectorized limb
products and exponent bins with bounded source reads and compact per-slice
evidence. The [independent tests](../tests/test_weighted_balance.py) use
rational products on original values, including binary64 extrema, subnormals,
mixed-endian integers and the full-width carry case.

## Reproduction

```bash
array-audit demo --out mass
python examples/eigenmode_contract.py --out /tmp/array-audit-example
```

The first command generates an eight-step periodic upwind trajectory.
A volume of 0.5 m³ crosses each cell face per step. Cell volumes alternate
between 1 and 4 m³. Equal and opposite density changes of $2^{-20}$ kg/m³
are injected at step 3 and reversed at step 4. Across 64 pairs, the first
mass discrepancy is $64(4-1)2^{-20}=3\cdot 2^{-14}$ kg. The two discrepancies
cancel over time, so each snapshot needs its own balance.

The second experiment compares analytic discrete sine modes with independently
computed sparse eigenvectors of a Dirichlet Laplacian and a perturbed operator.
It also tests an unweighted conservative update followed by a coherent bias.

![A pointwise pass can hide a global drift in a 4,096-cell unweighted update.](conservation-balance.png)

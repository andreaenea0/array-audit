# Scientific comparison contracts

The three modes answer different questions. Pointwise tolerance can neither
identify basis equivalence in a degenerate eigenspace nor bound a global
sum error. A passing balance does not establish a passing pointwise test.
Where appropriate, use both checks.

## Invariant column spaces

For full-column-rank A and B of shape N × k in the same Euclidean coordinate
basis, let P_A and P_B be the orthogonal projectors onto their column spaces.
The largest principal angle gives the operator norm of P_A − P_B; the
Frobenius distance is the square root of twice the sum of squared principal
sines. These distances are invariant under nonsingular changes of either
column basis, including complex phase rotations.

A joint sequential tall-skinny QR factors [A B] by stacking each row block
beneath the retained R from the preceding block. In exact arithmetic
[A B] = Q R with Q an isometry; applying it preserves all inner products
of the reduced operands. SVDs of the two k-column blocks of R obtain
orthonormal bases U and V in at most 2k rows. The singular values of
V − U(U*V) provide principal sines, avoiding the cancellation of computing
sqrt(1 − cos² θ) for small θ. Corresponding cosines are obtained from
U*V. Independent power-of-two operand scaling avoids many overflow and
underflow cases without changing column spaces.

Work buffers are O((block_rows + k)k); no N × N projector is formed.
This is sequential TSQR, not a distributed solver. Numerical singular
values, angles and rank tests depend on arithmetic and blocking; these
are estimates, not certified decisions. Rank smaller than k at the explicit
relative threshold fails closed. Very ill-conditioned bases can make
reported angles inaccurate even above the rank threshold. Do not use
exact zero as a numerical subspace tolerance. There is no automatic
degeneracy detection, overlap/mass metric, or comparison of eigenvalues.

References:
- Demmel et al., *Communication-optimal parallel and sequential QR and LU
  factorizations*, SIAM J. Sci. Comput. 34 (2012),
  [DOI 10.1137/080731992](https://doi.org/10.1137/080731992).
- [LAPACK Users' Guide: eigenvector and invariant subspace conditioning](https://www.netlib.org/lapack/lug/node90.html).
- [SciPy dense subspace angles](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html),
  used as an independent numerical oracle in the tests.

## Exact additive balance

For finite real stored values, the balance is

    D = sum(B) - sum(A)
    T = atol + rtol |sum(A)|
    PASS iff |D| <= T.

All four quantities are evaluated exactly for the represented input values
and binary64 tolerances, regardless of accumulation order. Each nonzero
binary64 number is an integer significand times a power of two; every value
is a multiple of 2^-1074. Split the significand into 32-bit and 21-bit
limbs, bin by exponent, and accumulate signed limbs within blocks of at
most 2^20 entries. Even the maximum absolute partial limb sum is less
than 2^52, so each binary64 integer addition in the bin is exact.
Recombine the bins using Python integers at the common exponent.
Binary16 and binary32 convert exactly to binary64 first. Integer inputs
use signed/unsigned 32-bit limbs and integer partial sums. The final
threshold comparison uses rational arithmetic. Zero, empty arrays and
nonfinite inputs are explicitly handled; nonfinite values fail rather
than being silently excluded. This does not compute weighted integration.

The receipt encodes exact results as a decimal integer string `mantissa`
and integer `exponent2`, representing mantissa × 2^exponent2.
This remains lossless even in consumers without arbitrary-size JSON
number support. For example, 1 × 2^-18 equals approximately 3.8147e-6.

The algorithm is a binned exact summation method; exact accumulators
are established prior art, including R. M. Neal,
[*Fast exact summation using small and large superaccumulators*](https://arxiv.org/abs/1505.05571).
The contribution here is integration with bounded source reads, exact
regression decisions and file fingerprints, not invention of exact summation.

## Reproduction

Run the independent finite-difference eigenproblem and conservative periodic
cell-mass update:

    PYTHONPATH=. python examples/eigenmode_contract.py --out /tmp/array-audit-example

The eigenproblem is analytic discrete sine modes versus independent SciPy
ARPACK sparse solver, not artificial relabeling of a single solver result.
The perturbed problem adds a potential 25x. The cell-mass test uses a
periodic convex mix of one cell and three translates with precisely representable dyadic values and
then an artificial coherent bias. Both demonstrate distinctions between
the test contracts, not solver accuracy in general.

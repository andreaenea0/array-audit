# Numerical method and receipt invariants

Array Audit is a regression audit for decoded numerical arrays, not a physical
validator. In particular, agreement within a tolerance is distinct from
bit-for-bit identity and does not imply a correct simulation.

## Certified tolerance decisions

For a finite pair y (candidate) and x (reference), acceptance is the exact
real-number predicate

    |y − x| ≤ a + r |x|,

where x, y, a and r denote the exact values of their binary floating-point
representations. CLI tolerances are parsed as binary64. For integers, the
difference and tolerance predicate use exact integer and rational arithmetic.
For binary16/32/64 floating values, conversion to binary64 is exact.

Direct binary64 evaluation can return the wrong boolean near the boundary
because subtraction, multiplication and addition round. It can also overflow
even when the exact comparison is meaningful. Array Audit uses a two-stage
predicate:

1. Compute enclosing intervals D = [d−, d+] for the exact absolute difference,
   and T = [t−, t+] for the exact tolerance. A binary64 result is enclosed
   using its immediate predecessor and successor (outward rounding).
   For the tolerance, enclose the nonnegative product r|x| first, add a to
   the lower and upper endpoints separately, and round each outward again.
   Lower bounds are clipped at zero. Zero operands can be treated exactly.
2. If d+ ≤ t−, accept; if d− > t+, reject. Otherwise evaluate the original
   predicate using exact rational arithmetic derived from the binary64 inputs.

The interval decisions are sufficient, not heuristic: an accepted interval
implies d ≤ d+ ≤ t− ≤ t; a rejected interval implies d ≥ d− > t+ ≥ t.
Separate product and sum operations avoid reliance on implicit fused
multiply-add. If an operation overflows, the outward interval still encloses
the exact value; unresolved comparisons fall back to rationals. Exact equal
finite pairs need no arithmetic at all. The implementation assumes ordinary
IEEE-754 binary64 NumPy operations, including gradual underflow.

The proof concerns **the tolerance boolean and counts**, not the displayed
error magnitudes. Magnitudes use NumPy's available long-double accumulator;
the receipt records its precision, and an unrepresentable result is marked
explicitly. It is not safe to claim byte-identical entire JSON receipts
between different accumulator platforms or NumPy versions.

The tests use an independent Python Fraction oracle on random finite IEEE
bit patterns and deliberately adjacent values around rounded tolerances,
including subnormal values and overflow boundaries.

For offline queries at new tolerances, see the [exact upper-envelope reduction](frontier.md).

## Two different fingerprints

The container fingerprints bind the original bytes of the input files.
A Zarr directory fingerprint binds the sorted relative names and SHA-256
of every regular file, with length framing and a versioned domain. It ignores
empty directories. HDF5 and NetCDF digests cover the entire container, not just the selected
dataset. Classic NetCDF CDF-1/2 is accessed as a raw numeric variable with
unit-stride bounded blocks from a memory map. HDF5-based NetCDF uses the
HDF5 dataset reader. CF scale/offset, missing flags and coordinate metadata
are not automatically decoded in either case.

The logical bit fingerprint answers a different question: did a storage
conversion preserve the decoded array representation? It is SHA-256 of:

- a versioned domain prefix;
- a length-framed canonical JSON object containing shape and little-endian dtype;
- the values' bit representation, in logical C order and canonical little endian.

Chunk size, physical storage order and compression do not enter the logical
hash. Signed zeros and NaN payloads are preserved in the decoded bits: they
may produce different hashes even when the comparison policy treats the
values as equal. Storage codecs that alter a payload may change the logical
hash. The default comparison requires matching input dtype including endian. With mixed floating types enabled, each input retains its own width in the hash. There is no comparison-level logical hash on shape or dtype mismatch.

For a NumPy input the source hash covers the full logical array, with the
same canonical framing. A memmap passed as an array follows this rule. Pass
a path instead when the container bytes and snapshot stamps matter.

With a region selected, the logical fingerprint binds the compared subarray,
while the receipt separately binds its full-container fingerprint and region
bounds. A logical hash is not a signature, nor a substitute for checking
coordinate systems, units or scientific metadata.

## Localization and floating-point distance

The tolerance failure envelope gives inclusive minimum and maximum
coordinates along every axis, in the original input index space. Consecutive
failure runs are continuous in the selected region's C-order traversal.
They are **not** geometrically connected components; runs may cross a row
boundary. Keeping a previous run endpoint makes the summary invariant under
different chunk boundaries.

For each finite equal-dtype float pair, the ULP diagnostic maps the IEEE bit
pattern to an ordered unsigned integer, merging the two signed zeros. Its
distance is the absolute integer difference. This preserves order across
signs and avoids overflow in the subtraction. The reported maximum and its
first coordinate are diagnostics only; ULP distance is not used as a tolerance
in this release. Nonfinite values are excluded from ULP statistics. Mixed floating dtypes have no common ULP diagnostic.

## Scope of reproducibility

The regression contract supports named comparisons and strict, nonempty
rectangular regions with zero-based half-open bounds. Units are descriptive
labels, never implicit unit conversions. Each case must pass its own
tolerance; absent/invalid sources are errors, never successes. Receipt
fingerprints and case results make the intended policy inspectable.

Working buffers scale with the element limit and number of dimensions, not
the total array size. A local storage backend may still cache/decompress
whole native chunks; filesystem pages and Zarr file inventories also require
memory. A suite caches the fingerprint per absolute container path and checks the corresponding file stamps on each use.
Inputs must remain immutable during the run, and the stamp checks are not a
transactional snapshot.

Existing testing and diff tools remain useful: [NumPy assert_allclose](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html),
[NumPy ULP assertions](https://numpy.org/doc/stable/reference/routines.testing.html)
and [xarray testing](https://docs.xarray.dev/en/stable/api/testing.html) provide
general-purpose assertions. Array Audit focuses on combining local bounded
storage reads, exact tolerance decisions, deterministic evidence and
location-aware diagnostics in one instrumentable workflow. No claim is made
that any individual mathematical operation is novel.

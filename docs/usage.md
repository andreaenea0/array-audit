# Usage and comparison semantics

## Regression contracts

A simulation often has fields with different physical tolerances, or regions
where numerical accuracy is especially important. A JSON policy makes these
requirements explicit and reproducible.

```json
{
  "version": 1,
  "cases": [
    {
      "name": "temperature",
      "reference": {"path": "reference.h5", "dataset": "/temperature"},
      "candidate": {"path": "candidate.zarr", "dataset": "/temperature"},
      "units": "K",
      "atol": 0.000001,
      "rtol": 0.000001
    },
    {
      "name": "critical region",
      "reference": {"path": "reference.h5", "dataset": "/temperature"},
      "candidate": {"path": "candidate.zarr", "dataset": "/temperature"},
      "units": "K",
      "region": [[16, 32], [64, 128], [64, 128]],
      "atol": 0.0000001
    }
  ]
}
```

```bash
array-audit suite policy.json > suite-receipt.json
```

Each case is checked independently. Region bounds are zero-based, half-open
and use the original index space. Failure coordinates remain absolute.
Relative file paths are resolved relative to the policy file; units are
labels, not conversions. The policy's SHA-256 and per-case receipts are
included in the result. Invalid sources return exit status 2.

## Defined comparison semantics

- Two selected arrays must have identical shape and dtype (including byte
  order); formats and physical chunking may differ. Supported types are bool,
  real floating point up to 64 bits, and integers up to 64 bits. Complex,
  object, structured, extended floating-point types and NPZ archives are
  rejected. No broadcasting, type promotion between inputs or pickle loading.
  HDF5 selectors must identify local hard-linked datasets; virtual and
  external storage are excluded. Zarr supports local directory stores only.
- Corresponding finite values are exact matches if they compare numerically
  equal. Both signed zeros compare equal; this is **not** a bitwise equality
  test. SHA-256 covers whole NPY, HDF5 or NetCDF files including headers and storage
  representation. For Zarr it binds the sorted relative file names and SHA-256
  of every regular file in the store, with length framing and a versioned
  domain prefix. The selected dataset is stored separately in the receipt.
  These are container fingerprints, not cross-format logical-value hashes.
- For finite pairs, a tolerance match satisfies
  `abs(candidate - reference) <= atol + rtol * abs(reference)`. Both
  tolerances default to zero. This condition is intentionally asymmetric.
  Specify tolerances in the physical units of your observable rather than
  relying on generic defaults.
- Same-sign infinities match. Any other pair involving infinity fails.
  Two NaNs match only with `--equal-nan`. Finite/nonfinite and unequal
  nonfinite pairs never become acceptable by increasing tolerances.
- Integer differences use Python's exact integer arithmetic, even at signed
  and unsigned 64-bit limits. Integer tolerance predicates use exact rational
  representations of the requested binary64 tolerances. Finite floating
  tolerance decisions use outward-rounded binary64 intervals; unresolved
  intervals are evaluated by exact rational arithmetic. The mathematical
  predicate is the reference-based formula above, including near equality,
  subnormal values and overflow. Reported error magnitudes (unlike the
  acceptance decision) use platform NumPy `longdouble` precision.
- Arrays are traversed in logical C order independent of physical storage.
  A mismatch coordinate is a zero-based list in the original shape (an empty
  list for a scalar). Shape or dtype mismatch returns a structured failure
  receipt with no numerical statistics.

### Error statistics

Absolute error is `abs(candidate-reference)`; reference-relative error is
`abs(candidate-reference)/abs(reference)`. Metrics cover **finite pairs**,
including pairs which failed the tolerance. A zero/zero pair contributes
zero relative error; a zero-reference/nonzero-candidate pair has undefined
(infinite) relative error and is counted explicitly. Max relative error is
null when any such pair exists. Nonfinite mismatches are reported
separately. Max errors are null if there are no finite pairs. An unrepresentable
floating error is null with an explicit overflow flag. Integer maximum
absolute differences are exact JSON integers (consumers that coerce JSON
integers to binary64 must account for possible precision loss).

The JSON is strict: no nonstandard NaN or Infinity literals. Input content
digests and the comparison policy are included, as are NumPy and floating
accumulator precision characteristics. Output excludes paths, timestamps,
machine identities, and chunk size, so equivalent chunk sizes produce the
same receipt on the same numerical platform. File digests distinguish storage
order even when values match. The logical bit digest is independent of
storage format and iteration chunk size; signed zeros and NaN payloads
remain distinct. Receipt schema v2 adds failure bounds, C-order runs,
bounded failure samples and maximum finite ULP distance. See the
[numerical method](numerical-method.md) for precise definitions.

### Exit codes

| Status | Meaning |
|---:|---|
| 0 | All values pass the tolerance, or an identical empty array |
| 1 | At least one failure, or mismatched shape/dtype; inspect JSON |
| 2 | Invalid input, unsupported data type, argument or I/O error (stderr) |

## Limits and safety

Memory-mapped NPY/NetCDF classic and bounded rectangular HDF5/Zarr reads avoid
materializing both full arrays. The comparison's temporary buffers scale
with the requested element limit. Storage libraries may decompress or cache
whole on-disk chunks; OS page cache and Zarr file inventories may add memory.
Container hashing performs an additional sequential read of each input
file/store. Local Zarr directories containing symlinks are rejected. The integer comparison uses a Python loop over
mismatches to preserve exact differences, so dense mismatching integer
arrays are slower than a vectorized float comparison. No performance
claim is made beyond bounded-sized buffers.

Inputs must remain immutable for the duration of a run. File identity and modification timestamps (and Zarr file inventories) are
checked to detect obvious concurrent changes; this is not a transactional
snapshot or a defence against a
writer deliberately changing data during the run. A receipt says nothing
about whether a tolerance is scientifically justified. It does not establish
algorithmic correctness, numerical convergence, agreement in physical
units, or hardware independence.

Tests include mismatches at chunk boundaries, Fortran storage order,
NaN/infinities, signed zero, int64 and uint64 limits, extreme floats,
subnormals, scalars and empty arrays, shape/dtype mismatch, malformed inputs, CLI exit status, cross-format equivalence, compressed HDF5,
Zarr v2/v3 local stores, selectors and bounded C-order blocks.

## Invariant spaces and additive balances

Use `array-audit subspace REF CAND --max-sin T` for two equal-shape,
full-column-rank matrices of real or complex eigenvectors in a common
Euclidean row basis. The optional `--rank-rtol` (default 1e-12) is a
relative numerical rank guard, and `--chunk-rows` controls row reads.
The receipt contains principal sines, angles, maximum sine, projector
Frobenius distance, ranks and the working dtype.

Use `array-audit balance REF CAND --atol T --rtol R` to compare exact
unweighted sums of finite stored values. Different real dtypes are allowed
on the same shape. Reported exact quantities use string mantissas and
binary exponents. The balance threshold is relative to the reference sum,
not individual entries.

Both modes support the same local dataset selectors as pointwise comparisons;
they bind the original containers and policy. See
[scientific contracts](scientific-contracts.md) for mathematics and limits.

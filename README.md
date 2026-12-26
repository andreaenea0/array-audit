# Array Audit

A compact command-line tool for comparing numerical results stored in NumPy
`.npy` arrays. Its purpose is to make local numerical regression checks
reproducible: a comparison emits a JSON receipt with content digests, exact
and tolerance match counts, error bounds and the first mismatching coordinate.

Typical uses include independent re-runs of a simulation, checking a
scientific implementation after an optimization, and comparing CPU and
accelerator outputs when those outputs are available as files. The program
itself is a CPU-only reader. It does not need a GPU, network, or external
service, and it never writes to the input arrays.

This is a small practical utility, not a new numerical comparison algorithm.
It builds on NumPy's memory-mapped arrays and documented
[reference-based closeness convention](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html).

## Quick start

Tested with Python 3.12 and NumPy 2.3.5. A working NumPy installation is the
only runtime dependency.

```bash
python array_audit.py reference.npy candidate.npy
python array_audit.py reference.npy candidate.npy --atol 1e-8 --rtol 1e-6 > comparison.json
python array_audit.py reference.npy candidate.npy --equal-nan --chunk-elements 100000
python -m unittest -v test_array_audit.py
```

Try an entirely synthetic example:

```python
import numpy as np

reference = np.array([[1.0, 0.0], [3.0, 4.0]])
candidate = reference.copy()
candidate[1, 0] += 1e-7
np.save("reference.npy", reference)
np.save("candidate.npy", candidate)
```

The exact check returns exit status 1 and reports the first mismatch at
`[1, 0]`. With `--atol 1e-6` it returns 0 even though the exact mismatch
remains visible in the receipt. This separation is useful because tolerance
acceptance does not establish exact numerical equivalence.

## Defined comparison semantics

- Inputs must be two existing single-array NPY files with identical shape
  and dtype (including byte order). Supported types are bool, real floating
  point up to 64 bits, and integers up to 64 bits. Complex, object, structured,
  extended floating-point types, and NPZ archives are rejected. There is no
  broadcasting, type promotion between inputs, or pickle loading.
- Corresponding finite values are exact matches if they compare numerically
  equal. Both signed zeros compare equal; this is **not** a bitwise equality
  test. SHA-256 covers whole NPY files, including their headers, storage order
  and byte representation.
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
  representations of the requested binary64 tolerances. The finite floating
  arithmetic is performed in the platform's NumPy `longdouble` precision;
  exact rational predicates resolve overflow cases. In ordinary finite cases
  the convention is the same as NumPy's isclose, but numerical boundary
  rounding may differ because the precision differs.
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
same receipt. File digests distinguish storage order even when numerical
values match.

### Exit codes

| Status | Meaning |
|---:|---|
| 0 | All values pass the tolerance, or an identical empty array |
| 1 | At least one failure, or mismatched shape/dtype; inspect JSON |
| 2 | Invalid input, unsupported data type, argument or I/O error (stderr) |

## Limits and safety

Memory-mapped input and buffered iteration avoid materializing both full
arrays. Temporary array memory is proportional to the requested chunk
size; the OS may cache file pages. File hashing performs an additional
sequential read per input. The integer comparison uses a Python loop over
mismatches to preserve exact differences, so dense mismatching integer
arrays are slower than a vectorized float comparison. No performance
claim is made beyond bounded-sized buffers.

Inputs must remain immutable for the duration of a run. File identity
and modification timestamps are checked to detect obvious concurrent
changes; this is not a transactional snapshot or a defence against a
writer deliberately changing data during the run. A receipt says nothing
about whether a tolerance is scientifically justified. It does not establish
algorithmic correctness, numerical convergence, agreement in physical
units, or hardware independence.

Tests include mismatches at chunk boundaries, Fortran storage order,
NaN/infinities, signed zero, int64 and uint64 limits, extreme floats,
subnormals, scalars and empty arrays, shape/dtype mismatch, malformed
inputs, and CLI exit status.

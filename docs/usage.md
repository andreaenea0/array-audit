# Usage and comparison semantics

Use a **reference first**, then a candidate. All commands read local data.
Comparison commands write strict JSON to stdout by default. Logs and errors go to stderr.

| Command | Required inputs | Optional controls |
|---|---|---|
| `array-audit REF CAND` | Same shape and dtype by default | `--atol`, `--rtol`, `--region`, `--equal-nan`, `--allow-mixed-float`, `--frontier`, `--failure-samples` |
| `array-audit record REF CAND` | Same pointwise inputs | Dataset, region and dtype options |
| `array-audit diff OLD.json NEW.json` | Two frontiers against the same reference | `--format text`, `json`, `junit` or `html` |
| `array-audit locate OLD.json REF NEW` | Baseline frontier, same reference and trial array | `--mask NEW.npy`, `--failure-samples`, `--format html` for 2-D maps |
| `array-audit recheck RECEIPT` | Saved pointwise frontier | `--atol`, `--rtol`, `--case` |
| `array-audit balance REF CAND` | Same shape, real inputs | `--atol`, `--rtol`, `--weights`, `--per-slice` |
| `array-audit subspace REF CAND` | Same matrix shape and `--max-sin` | `--weights`, `--rank-rtol`, `--chunk-rows` |
| `array-audit suite POLICY` | One or more named cases | `--chunk-elements` |
| `array-audit demo` | No input files | `--out NEW_DIR`, `--frontier` or `--membrane` with `--out` |

`--format text` prints a short explanation. `--summary` prints the same explanation
to stderr while retaining a machine-readable stdout. `--format junit` emits one
XML test case per check. `--format html` creates a self-contained, interactive
report for pointwise, diff, locate and recheck commands. On incompatible shapes or dtypes,
the pointwise HTML output reports the failure without a chart.

## Recording a baseline

```bash
array-audit record reference.npy validated.npy > baseline.json
array-audit record reference.npy trial.npy > trial.json
array-audit diff baseline.json trial.json --summary > change.json
```

`record` writes a pointwise JSON receipt with a frontier. Its status is 0 for
a successful capture, even if the two arrays differ. The receipt's `passed`
field and statistics describe zero tolerances. The default sample count is
zero. Incompatible inputs, unmatched nonfinite pairs and an oversized frontier
cause status 2. Use ordinary pointwise comparison to diagnose these cases.
An existing pointwise `--frontier` receipt also works as a baseline.

`diff` returns 1 for any loss of passing policies, including when another
policy improves. Its HTML view initially selects a distinguishing binary64
pair when available. Moving the cursor changes the displayed decisions only.
See [how the global test works](dominance.md).

## Finding every affected cell

```bash
array-audit locate baseline.json reference.npy trial.npy --mask loss.npy --format text
```

Every true entry in `loss.npy` loses at least one absolute and relative
tolerance pair the whole baseline passed. Supply the original reference
and the new field. Use `--reference-dataset` and `--candidate-dataset` to
select variables. The region and comparison settings come from `baseline.json`.
The NPY path must be new. For a nonempty 2-D region with up to 16,384
affected positions, use `--format html > map.html` to inspect each loss and
try a replay. See the [map, proof and data disclosure](localization.md).

## NumPy inputs

The Python functions `compare`, `locate`, `compare_balance` and `compare_subspace`
accept file paths, plain NumPy arrays and memmaps in any combination.
This includes weights. Strided, transposed and read-only views work directly.
The caller must keep the underlying memory unchanged for the full call.
A read-only view cannot protect against writes through other aliases.

In-memory inputs have `format="ndarray"`. Their source fingerprint covers the
whole logical array in C order, including for a regional comparison. No file
is created. Datasets apply only to file-backed inputs supplied as paths.
Resolve masks, units and other subclass semantics before passing a plain
array. Array Audit rejects implicit conversion of masked arrays.

## Storage

| Input | Python dependency | Dataset selector |
|---|---|---|
| `.npy` | NumPy | Omit |
| `.h5`, `.hdf5`, `.hdf` | h5py | Required, e.g. `/step/density` |
| `.zarr` | Zarr 3, local v2 or v3 stores | Omit for a root array |
| `.nc`, classic CDF-1 or CDF-2 | SciPy | Required root variable |
| `.nc`, HDF5-based | h5py | Required internal dataset |

```bash
array-audit balance ref.h5 new.zarr --reference-dataset /density \
  --candidate-dataset /density --weights mesh.h5 --weights-dataset /volume \
  --per-slice 0 --atol 1e-4 --summary > mass.json
```

NetCDF reads raw values. Decode scale, offset, missing flags and units yourself
when comparing physical quantities. The tool assumes matching coordinates.
NPZ archives, objects, pickle, structured arrays, extended floating point,
external or virtual HDF5 storage, soft links and symlinks inside Zarr stores
are unsupported.

## Regression contracts

A suite can check local accuracy, mass at each time step and an eigenspace
in the same CI job. This example assumes `density` has shape `(time, z, y, x)`
and `volume` has shape `(z, y, x)`.

```json
{
  "version": 1,
  "cases": [
    {
      "name": "density",
      "reference": {"path": "ref.h5", "dataset": "/density"},
      "candidate": {"path": "new.h5", "dataset": "/density"},
      "allow_mixed_float": true,
      "frontier": true,
      "atol": 0.000001,
      "units": "kg/m³"
    },
    {
      "name": "mass per step",
      "mode": "balance",
      "reference": {"path": "ref.h5", "dataset": "/density"},
      "candidate": {"path": "new.h5", "dataset": "/density"},
      "weights": {"path": "mesh.h5", "dataset": "/volume"},
      "per_slice": 0,
      "atol": 0.0001,
      "units": "kg"
    },
    {
      "name": "doublet",
      "mode": "subspace",
      "reference": {"path": "ref.h5", "dataset": "/modes"},
      "candidate": {"path": "new.h5", "dataset": "/modes"},
      "max_sin": 0.000001,
      "chunk_rows": 4096
    }
  ]
}
```

```bash
array-audit suite policy.json --summary > suite.json
array-audit recheck suite.json --case density --atol 1e-6 --rtol 1e-7
```

Paths are relative to the policy file. Case names must be unique. Units
are labels. A missing `mode` means `pointwise`. Unknown fields, duplicate
JSON keys and options for other modes are rejected. The policy size limit
is 1 MiB. Source errors are recorded per case and remaining cases still run.
Suite JSON contains the raw policy SHA-256, ordered case receipts and counts
of passes, regressions and errors. The test runner returns the highest status.

To try a real policy without preparing input files, run `array-audit demo --out mass`
and `array-audit suite mass/policy.json --format text`. The suite deliberately
returns 1. The demo itself returns 0 when it detects the expected defects.

## Defined comparison semantics

Finite pairs satisfy $|b-a|\leq t+r|a|$ with reference $a$, candidate $b$,
absolute tolerance $t$ and relative tolerance $r$. Tolerances are nonnegative,
finite binary64 values and default to zero. See the [numerical method](numerical-method.md).

- Pointwise checks support bool, integer types up to 64 bits and binary16/32/64
  real floats. Dtypes including endian and shapes must match. With
  `--allow-mixed-float`, two floating dtypes can differ. The exact test uses
  both original values. No integer-to-float promotion or broadcasting occurs.
- Both signed zeros compare equal. Same-sign infinities match. Two NaNs
  match only with `--equal-nan`. Other nonfinite pairs fail for all tolerances.
- Region bounds are zero-based, half-open, one nonempty interval per axis.
  `--region 16:32,64:128,64:128` corresponds to the policy field
  `"region": [[16,32],[64,128],[64,128]]`. Coordinates stay absolute.
- `--frontier` adds a versioned set of witnesses. `--format html` enables it
  automatically. See [derivation, limits and data disclosure](frontier.md).

### Error statistics

Pointwise schema 2 reports totals, exact and tolerance matches, first mismatch
coordinates, nonfinite categories, maxima, a failure bounding box, consecutive
C-order runs and the first failures. `--failure-samples` is 8 by default and
accepts 0 through 1,000. A scalar has coordinate `[]`. Incompatible shapes or
dtypes yield a failed receipt with null statistics.

Maxima cover finite pairs including failures. Integer absolute differences are
exact JSON integers. Use a reader preserving large integers. Floating magnitudes
use NumPy long double and are exported as binary64. A nonzero change from zero
makes the maximum relative error undefined. Undefined, absent and overflowing
metrics use null with flags or counts. The ULP diagnostic is null for mixed
floating dtypes. CLI JSON never uses bare NaN or Infinity literals.

## Invariant spaces and additive balances

```python
from array_audit import compare_balance, compare_subspace

mass = compare_balance("a.npy", "b.npy", weights="volumes.npy", per_slice=0, atol=1e-4)
modes = compare_subspace("u.npy", "v.npy", weights="mass-diagonal.npy", max_sin=1e-6)
```

**Balance.** Different real dtypes are allowed. A shared array of weights must
match the whole field, or exactly one slice when `--per-slice AXIS` is given.
Weights must be finite and nonnegative with at least one positive entry per
integral. Invalid weights are input errors. A nonfinite field value fails even
at zero weight. Without weights, the operation sums stored values directly.

`--per-slice 0` keeps the first axis and reduces every other axis. Any
nonnegative in-range axis with at least one index is supported. A slice passes
when the absolute drift is at most `atol + rtol * abs(reference_sum)`.
The report stores the failed count, first failure and finite slice maximizing
`abs(drift) - budget`, favoring the first index on ties. The latter is reported
even if all slices pass. Each exact quantity is `int(mantissa) * 2**exponent2`.
Use `fractions.Fraction(2) ** exponent2` for lossless decoding.

**Subspace.** Inputs must be equally shaped, finite, real or complex floating
matrices with one basis vector per column. Optional weights are a single strictly
positive vector of length equal to the row count. The rank threshold
`--rank-rtol` defaults to `1e-12` and applies **after** weighting.
`--max-sin` lies in `[0, 1]`. Rank deficiency fails the check. Nonfinite
matrix entries or invalid weights are input errors. See [mathematical assumptions](scientific-contracts.md).

Balance and subspace receipts retain schema 1 for the original unweighted,
unsliced interface. Weights or per-slice checks use schema 2, recording the
weights' fingerprint when present. Receipts retain execution parameters.
Numerical angle estimates can vary with QR blocking and the linear algebra library.

### Exit codes

| Status | Meaning |
|---:|---|
| 0 | All checks pass |
| 1 | At least one regression, including incompatible pointwise shape or dtype |
| 2 | Invalid input, policy, unsupported operation or execution error |

## Limits and safety

Block reads default to 262,144 elements or 4,096 subspace rows. Balance blocks
are capped at 1,048,576 elements. Storage libraries may decompress or cache
whole native chunks. OS page cache and Zarr file inventories add memory.
Dense integer mismatches require a Python loop. Choosing an axis that cuts
across storage chunks can increase I/O.

Keep inputs immutable throughout a run. Container fingerprints cover entire
files or framed Zarr inventories. A suite reuses each fingerprint for the same
absolute path while checking file stamps on each use. These checks detect
common concurrent modifications without providing a transactional snapshot.
Pointwise logical hashes separately bind decoded bits in C order, including
signed zero and NaN payloads. Treat saved policies, arrays and receipts as
trusted inputs. Reports may contain sensitive values and coordinates.

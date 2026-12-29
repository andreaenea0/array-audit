# Changelog

## 0.7.0

- Add `locate` to Python and the CLI. Find every cell that can break any
  previously passing tolerance pair. Return exact certificates and optionally
  stream a boolean NPY mask. The old candidate is unnecessary.
- Link a 2-D map to an error plot in a standalone HTML report. Inspect
  individual cells, sweep tolerances and replay verified failures offline.
- Add a [mixed precision experiment](docs/localization.md) with a packed
  selector, an independently decoded result and a full compatibility check.
  Extend the heat benchmark to measure localization.
- Keep pointwise receipts, saved frontiers and the `diff` contract compatible.

## 0.6.0

- Add `record` and `diff` to check whether a release preserves all previously
  passing tolerance pairs against a fixed reference. Return exact gaps, the
  responsible cells and verified binary64 examples when available.
- Accept plain NumPy arrays, strided views and memmaps in the pointwise,
  balance and subspace APIs, including weights.
- Compare two runs in one offline HTML file. Reproduce the controlled
  three-step change in the heat experiment and inspect the resulting loss.
- Move the implementation into the `array_audit` package. Keep the public
  function imports, command and version 1 frontier receipts compatible.
  Code that imported implementation modules directly must use package paths
  such as `array_audit.storage` in place of `array_audit_storage`.
- Replace the manual repository checksum list with release artifact hashing
  instructions. The numerical source and frontier hashes are unchanged.

## 0.5.0

- Store the exact pointwise tolerance frontier and recheck new policies
  without reopening data. Inspect the limiting cell in a portable HTML report.
- Compare different real floating dtypes on request, preserving original bits.
- Accumulate exact weighted products and sums on nonuniform grids. Test
  individual slices to isolate drift that cancels over time.
- Compare real and complex subspaces with positive diagonal mass weights.
- Combine all modes in version 1 policies, share container fingerprints
  within a run and emit text or JUnit alongside the existing JSON interface.
- Add runnable heat and mass examples, oracle tests and measured baselines.

## 0.4.1

- Separate source, tests, documentation and reproducible experiments.
- Document input/output contracts with three data-derived scientific figures and generating scripts.
- Preserve the installed command and Python module names.

## 0.4.0

- Add invariant subspace comparison using joint sequential TSQR.
- Add exact streaming additive balances with dyadic receipts.
- Validate independent finite-difference eigenmodes, coherent conservation
  drift, mixed formats, complex bases, rank guards and independent oracles.

## 0.3.0

- Certify floating-point tolerance decisions with interval filtering and an
  exact rational fallback.
- Add storage-independent bit fingerprints, regional diagnostics,
  comparison suites and raw NetCDF support.
- Measure HDF5 memory use and reproduce a public NCEP reanalysis round trip.

## 0.2.0

- Extend local array comparisons to HDF5 and Zarr.

## 0.1.0

- Initial bounded NumPy comparison engine and JSON receipts.

# Changelog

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

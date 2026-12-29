# Contributing

Array Audit is a research utility. Changes should preserve the stated
comparison semantics and the reproducibility of its receipts.

- Explain the scientific or numerical use case, including expected behavior.
- Add a small regression reproducer. Prefer an independently calculated
  reference over an expected value taken from the implementation.
- Exercise the affected formats if the change touches storage.
- Preserve pointwise receipts and exact balance results across buffer sizes.
  Use numerical error bounds for subspaces. Document schema changes.
- Be explicit about unsupported cases, particularly nonfinite values,
  packed data, integer limits and concurrent modifications.
- Claims about performance must include the workload, baseline, environment
  and command. Do not equate a synthetic regression check with physical validation.

Run the suite locally from a checkout.

```bash
python -m pip install -e '.[all]'
python -m unittest -v
array-audit demo
```

The Python tests also compare the offline JavaScript arithmetic with Python
when Node is available. To exercise the minimal configuration, install only
the project in a fresh environment and rerun the tests. Optional readers and
SciPy oracles are skipped in that configuration.

For formatting and linting, run the following in the repository root.

```bash
pip install ruff
ruff check .
ruff format --check .
```

Do not include proprietary input data, credentials or large scientific
datasets in a pull request. Share a small synthetic reproducer or a public
data locator with its provenance instead.

## Reproduce the figures and verify a release

The [benchmark guide](docs/benchmarks.md) includes the data sources and
commands. The heat fixture is a recorded run. A new platform may choose
different boundary cells. Regenerate its JSON, HTML and figure together
when updating the example.

For a release, build the source distribution and wheel and record the
digests of those exact artifacts with the release.

```bash
python -m pip install build
python -m build
python -m pip hash dist/*
```

The public Python API is exported by [array_audit](src/array_audit/__init__.py).
The numerical kernels are independent of the command-line parser.
Changes to the receipt format should include a check against previously
saved receipts. The heat example tests both the recorded verdicts and the
standalone HTML generated from the two receipts.

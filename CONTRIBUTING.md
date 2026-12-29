# Contributing

Array Audit is a research utility. Changes should preserve the stated
comparison semantics and the reproducibility of its receipts.

- Explain the scientific or numerical use case, including expected behavior.
- Add a small regression reproducer; prefer an independently calculated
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

Build both distributions, then refresh the tracked checksum manifest
from the repository root with the intended changes staged.

```bash
python -m pip install build
python -m build
git ls-files -z -- ':!SHA256SUMS' | xargs -0 sha256sum > SHA256SUMS
sha256sum --check SHA256SUMS
```

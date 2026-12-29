# Contributing

Array Audit is a research utility. Changes should preserve the stated
comparison semantics and the reproducibility of its receipts.

- Explain the scientific or numerical use case, including expected behavior.
- Add a small regression reproducer; prefer an independently calculated
  reference over an expected value taken from the implementation.
- Exercise the affected formats if the change touches storage.
- Preserve equality of receipts across comparison buffer sizes on the same
  numerical platform. Document any necessary schema change.
- Be explicit about unsupported cases, particularly nonfinite values,
  packed data, integer limits and concurrent modifications.
- Claims about performance must include the workload, baseline, environment
  and command. Do not equate a synthetic regression check with physical validation.

Run the suite locally:

```bash
pip install '.[all]'
python -m unittest -v
```

Formatting and linting (optional developer tooling):

```bash
pip install ruff
ruff check .
ruff format --check .
```

Do not include proprietary input data, credentials or large scientific
datasets in a pull request. Share a small synthetic reproducer or a public
data locator with its provenance instead.

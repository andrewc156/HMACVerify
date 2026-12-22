# Contributing to HMACVerify

Create a Python 3.12 or 3.13 environment and run the checks from the project root.

```bash
python -m pip install -e ".[dev,benchmark,dashboard]"
ruff format src tests experiments dashboard
ruff check src tests experiments dashboard
mypy
python -m pytest -q --cov=hmacverify --cov-report=term-missing --cov-fail-under=90
hmacverify validate --all
hmacverify benchmark --profile quick
```

Keep changes small enough to verify independently. Include a regression test for
each bug fix and note any change in numerical equivalence or timing boundaries.

- Check published vector edits against the cited RFC section. Never derive a known
  answer from a library under test.
- Keep the reference encoder independent of the production packing logic. Changes
  to the on-wire interpretation require a format version decision and fixed examples.
- Test shape, dtype, byte order, traversal and storage independently. Include the
  relevant malformed or non-contiguous case.
- Use public fixtures. Keep private data, keys and local run directories out of Git.
- For measured claims, record the configuration and environment, and retain raw
  observations. Avoid timing thresholds in ordinary CI.

The [workflow](.github/workflows/tests.yml) runs the quick profile as an integration
test. Use larger profiles for explicit measurement work and inspect their reports
before drawing conclusions.

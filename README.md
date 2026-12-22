# HMACVerify

HMACVerify checks HMAC-SHA-256 and HMAC-SHA-512 against [RFC 4231](https://www.rfc-editor.org/rfc/rfc4231#section-4) using Python's standard library and PyCryptodome. It also checks what happens **before** authentication, when a numerical matrix becomes a byte string.

Consider a matrix with rows `[1, 2]` and `[3, 4]` stored as unsigned bytes. Reading by row gives `01 02 03 04`. Reading by column gives `01 03 02 04`. Both libraries can agree on the tag for either message. Only a separate encoding check can tell you which message matched the intended traversal.

## Quick start

Use Python 3.12 or 3.13 from the project root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,benchmark,dashboard]"
hmacverify validate --all
hmacverify benchmark --profile quick
hmacverify dashboard
```

Open [localhost:8501](http://127.0.0.1:8501) for the dashboard. Windows PowerShell users can create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

For validation alone, `python -m pip install .` installs the core package.
The `benchmark`, `dashboard`, `dev` and `notebook` extras keep plotting, interactive tools and development dependencies optional. All CLI commands also work through `python -m hmacverify`.

## What is being tested?

| Research question | Method |
|---|---|
| Does each library reproduce the published answers? | Check each library, digest and case independently, including the truncated result in case 5. |
| Do the two libraries agree on the same input? | Compare complete tags for text, binary data, empty messages, RFC inputs and matrices. |
| Do the intended bytes reach each library? | Check numerical expectations, compare two encoders and observe the constructor inputs. |
| Can the matrix representation be reproduced? | Test explicit byte orders, traversal, sparse normalization, round trips and memory layouts across a CI matrix. |
| How much does each stage cost? | Measure generation, serialization, HMAC and a separate end-to-end pipeline. |

For hash $H$, padded key $K_0$ and message $M$, [RFC 2104](https://www.rfc-editor.org/rfc/rfc2104#section-2) defines

$$
\operatorname{HMAC}_K(M)=H\left((K_0\oplus\mathrm{opad})\parallel H((K_0\oplus\mathrm{ipad})\parallel M)\right).
$$

The two library adapters return full binary tags. The [seven published cases](src/hmacverify/data/rfc4231.json) give $7\times2\times2=28$ independent reference assertions. Case 5 compares the first 16 bytes. Its separate agreement check still compares the complete tags.

### Example validation run

The following counts come from `hmacverify validate --all` on macOS arm64 with Python 3.12.7. The counts are individual assertions, separate from pytest's test count.

| Assertion | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|
| RFC reference | 28 | 0 | 0 | 0 |
| Full-tag agreement | 62 | 0 | 0 | 0 |
| Matrix specification | 16 | 0 | 0 | 0 |
| Independent serialization | 16 | 0 | 0 | 0 |
| Library input | 64 | 0 | 0 | 0 |

Only the reference rows compare against standardized answers. The matrix experiments are project-defined. The non-RFC key is public, `HMACVerify public test key v1` encoded as ASCII. Use nonsensitive data only.

```bash
hmacverify validate --reference
hmacverify validate --agreement
hmacverify validate --matrices
hmacverify validate --all --json checks.json --csv checks.csv
hmacverify environment
```

`validate` runs all suites by default. Exit status 0 means all selected checks passed, 1 means an assertion failed or was skipped, and 2 signals an execution or usage error. Each exported row records the case, kind, status, algorithm, library, input length, available comparison values and diagnostics.

## Numerical matrix encoding

```python
import numpy as np
from hmacverify.serialization import deserialize, serialize
from hmacverify.serialization.validation import reference_bytes

a = np.array([[1, 2], [3, 4]], dtype="uint16")
assert serialize(a, mode="raw", byteorder="big").hex() == "0001000200030004"

message = serialize(a, order="F", byteorder="little")
assert message == reference_bytes(a, order="F", byteorder="little")
np.testing.assert_array_equal(deserialize(message), a)
```

**Raw mode** emits the numerical payload, including indices for sparse storage. A dense $m\times n$ matrix with $b$ bytes per element occupies $mnb$ bytes. Raw bytes alone cannot distinguish a reshape or a same-width reinterpretation.

**Canonical mode** adds a 32-byte HVMX v1 header with version, type, storage, endianness, traversal, shape and length. HVMX accepts signed and unsigned 8-, 16-, 32- and 64-bit integers plus binary32 and binary64 floating point. It preserves floating-point bit patterns and explicitly stored sparse zeros. The serializer rejects duplicate coordinates. Dense, CSR and COO have distinct canonical encodings.

Read the [binary specification](docs/serialization_specification.md) for offsets, sparse examples and equivalence rules, and the [mathematical background](docs/mathematical_background.md) for index formulas.

## Experiments

[Download the four completed runs](docs/results/README.md) for 64,120 observations, summary statistics, environment details and figures.

```bash
hmacverify benchmark --profile quick
hmacverify benchmark --profile standard
hmacverify benchmark --profile full
hmacverify benchmark --config experiments/configurations/dimensions.json
hmacverify benchmark --resume RUN_ID
hmacverify report --run-id RUN_ID
```

Choose one profile per run. Replace `RUN_ID` with a printed identifier. `hmacverify report` without an ID regenerates the latest completed run.

| Profile | Purpose | Dimensions | Repetitions per pairing |
|---|---|---|---:|
| quick | Installation and pipeline check | 2, 16, 64 | 5 |
| standard | Laptop measurements | Powers of two through 1024 | 10 |
| full | Longer server experiment | Powers of two through 2048 | 20 |

Each run validates the public fixtures first. The benchmark fixes the seed, checks memory, warms up each pairing and shuffles execution order. The isolated HMAC timer receives a ready byte string. A separate invocation measures peak traced allocations. Summaries include the mean, median, sample standard deviation, IQR, extrema and approximate 95% mean intervals for eligible samples.

Each `results/RUN_ID/` contains raw CSV, JSON records, individual checks, environment and configuration metadata, checkpoints, summary tables, a Markdown report and ten figures in PNG, SVG and PDF. Use `--output PATH` to select another experiment root. See the [experimental design](docs/methodology.md) and [reproduction guide](docs/reproducibility.md).

### A measured dimension sweep

The [example configuration](experiments/configurations/dimensions.json) used C-layout dense `float64`, row-major traversal, little-endian canonical messages and ten repetitions per pairing. On this arm64 macOS run, a 2048 × 2048 matrix produced 33,554,464 bytes. The table shows isolated HMAC latency for that message.

| Library | Digest | Median (ms) | IQR (ms) |
|---|---|---:|---:|
| Python standard library | SHA-256 | 11.61 | 0.29 |
| Python standard library | SHA-512 | 19.78 | 0.32 |
| PyCryptodome | SHA-256 | 144.53 | 12.25 |
| PyCryptodome | SHA-512 | 102.44 | 6.64 |

![Median isolated HMAC latency for four library and digest pairs across eleven matrix dimensions](docs/example/execution_time.png)

At this size the lower median belonged to SHA-256 for Python and SHA-512 for PyCryptodome. That ordering describes this machine and software stack. The [440 observations](docs/example/measurements.csv) and [environment snapshot](docs/example/environment.json) allow the comparison to be checked independently.

## Dashboard and notebook

Run `hmacverify dashboard` or `streamlit run dashboard/app.py`. The overview and RFC pages run live checks. The matrix explorer accepts JSON or generated matrices, displays both byte streams and compares tags. The benchmark and history pages read completed runs, filter measured conditions and export files. They show instructions when no measurements exist.

```bash
python -m pip install -e ".[benchmark,notebook]"
jupyter lab notebooks/experimental_analysis.ipynb
```

The [notebook](notebooks/experimental_analysis.ipynb) reads a completed experiment, checks length invariants and compares conditional medians. Set `run_id` in its first code cell to replay a particular run.

## Architecture

```mermaid
flowchart LR
  R[Published RFC bytes] --> V[Reference checks]
  A[NumPy and SciPy matrices] --> S[HVMX encoder]
  A --> I[Independent struct encoder]
  I --> B[Byte checks]
  S --> B
  S --> H[Python and PyCryptodome]
  R --> H
  H --> V
  H --> E[Full-tag agreement]
  V --> O[CLI and dashboard]
  B --> O
  E --> O
  T[Seeded timing runs] --> F[Run files and figures]
  F --> O
  F --> N[Analysis notebook]
```

The [Python package](src/hmacverify/) separates adapters, serialization, verification, benchmarks, reporting and dashboard code. [Tests](tests/) exercise the installed CLI, binary format, properties, checkpoint recovery, plots and interactive controls. [CI](.github/workflows/tests.yml) targets Ubuntu, macOS and Windows on Python 3.12 and 3.13.

```bash
python -m pytest -q --cov=hmacverify --cov-report=term-missing --cov-fail-under=90
ruff check src tests experiments dashboard
ruff format --check src tests experiments dashboard
mypy
```

## Scope and future work

Passing these finite examples cannot prove security or universal correctness. Public test keys are unsuitable for protecting real messages. Timing results depend on system load, compiled dependencies and hardware. Traced allocations can miss native memory. HVMX v1 is specific to this project.

Useful extensions include testing on native big-endian hardware, verifying HVMX interoperability with another language and comparing repeated sessions under controlled CPU settings.

## References

- [RFC 2104, HMAC](https://www.rfc-editor.org/rfc/rfc2104) and [RFC 4231, test vectors](https://www.rfc-editor.org/rfc/rfc4231)
- [Python hmac](https://docs.python.org/3/library/hmac.html) and [PyCryptodome HMAC](https://www.pycryptodome.org/src/hash/hmac)
- [NumPy documentation](https://numpy.org/doc/stable/) and [SciPy documentation](https://docs.scipy.org/doc/scipy/)

See [CONTRIBUTING.md](CONTRIBUTING.md) for development checks. Project code is available under the [MIT license](LICENSE).

# Reproducing an experiment

## Set up a clean environment

Run these commands from the project root. Python 3.12 is the baseline.
The CI matrix also targets 3.13 on Linux, macOS and Windows.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,benchmark,dashboard,notebook]"
python -m pip check
hmacverify environment
```

On Windows PowerShell create the environment with `py -3.12 -m venv .venv` and
activate it with `.venv\Scripts\Activate.ps1`. UTF-8 is used for experiment files.
If the environment is headless, set `MPLBACKEND=Agg`.

For a small installation, `python -m pip install .` provides the core CLI and
matrix codecs. Add `benchmark` for timing and plotting, `dashboard` for Streamlit,
`notebook` for JupyterLab and `dev` for tests and quality checks.
Use `benchmark,notebook` together for the analysis notebook.

## Capture inputs before measuring

1. Work from a committed revision. An editable checkout records its Git HEAD when
   Git is available. An installed wheel outside a checkout may report `null`.
2. Keep CPU power settings and background workload stable. Run profiles one at a time.
3. Record dependency versions and the exact configuration. The supported version ranges
   are not a lockfile. To replay an environment on the same platform, preserve a package
   list alongside the run and use the original Python version and project revision.

```bash
python -m pip list --format=freeze > installed-packages.txt
hmacverify validate --all --json validation.json --csv validation.csv
hmacverify benchmark --profile quick
```

The CLI prints a run ID consisting of a UTC time and random suffix. New runs receive
new directories. `--output PATH` selects the experiment root on the benchmark,
report and dashboard commands. Paths in the following examples assume the default
`results` root. Replace `RUN_ID` with the printed identifier.

```bash
hmacverify benchmark --resume RUN_ID
hmacverify report --run-id RUN_ID
hmacverify dashboard
```

The runner writes one atomic JSON checkpoint after completing each configuration.
Interrupt with Ctrl+C. The next resume uses the original configuration and seed,
reuses completed configurations and restarts an interrupted configuration.
A changed runtime or revision blocks an unfinished resume to avoid silently pooling
measurements. Do not edit an active experiment or resume it in two processes at once.
Regenerating a report uses saved measurements. It does not rerun timers.

## Run directory

| File | Contents |
|---|---|
| `environment.json` | ID, start time in UTC, plan, Python, system, CPU, OpenSSL, package versions and available Git revision |
| `checks.json`, `checks.csv` | Individual conformance, agreement, serialization and library-input assertions |
| `checkpoints/*.json` | Per-configuration measurements or a memory skip |
| `measurements.csv` | One row per measured pairing and repetition |
| `results.json` | Structured data including metadata, completion time, checks, skips and measurements |
| `summary.csv`, `summary.json` | Per-configuration and per-metric statistics |
| `skipped.csv` | Only present for configurations skipped by memory preflight |
| `report.md`, `figures/` | Markdown report and ten figures in three formats |

Exported fixtures are public. Experiment records omit private keys, machine names
and local account paths. The matrix editor does not save entries to experiment
directories. Avoid sensitive data. Review any extra files before sharing a run.

## Replay the supplied dimension sweep

```bash
hmacverify benchmark --config experiments/configurations/dimensions.json
jupyter lab notebooks/experimental_analysis.ipynb
```

In the notebook, set `run_id` to the chosen folder name. By default the notebook
opens the latest summarized run. It checks dense message lengths, displays validation
counts, summarizes one matched representation and computes serialization-to-HMAC
ratios directly from its measurements. The [example snapshot](example/environment.json)
records the environment and configuration used for the README figure. Its
[raw table](example/measurements.csv) is sufficient to recompute the reported medians.

Check byte-for-byte conformance across platforms. Expect variation in latency,
throughput, peak allocations, IDs, timestamps and plot metadata. A repeated random
seed fixes the intended inputs within a pinned numerical stack. It does not make
wall-clock measurements identical.

# Benchmark results

These four runs contain 64,120 measured observations on macOS arm64. Each completed all planned matrix configurations. Timings depend on the machine, software versions and system load.

| Download | Observations | Recorded local revision | Matching GitHub revision |
|---|---:|---|---|
| [Quick](quick.zip) | 960 | `0cd1afb` | [`e90b775`](https://github.com/andrewc156/HMACVerify/commit/e90b77583bfeeca964316f00d3c84e16f3faed01) |
| [Standard](standard.zip) | 6,400 | `a3ad07f` | [`0ed95b0`](https://github.com/andrewc156/HMACVerify/commit/0ed95b069d411ccf56becd368f22ac7f35364a6a) |
| [Full](full.zip) | 56,320 | `9d5a42b` | [`2c223da`](https://github.com/andrewc156/HMACVerify/commit/2c223daa9632c577c72e923d54d340e0a54671eb) |
| [Dimension sweep](dimensions.zip) | 440 | `a3ad07f` | [`0ed95b0`](https://github.com/andrewc156/HMACVerify/commit/0ed95b069d411ccf56becd368f22ac7f35364a6a) |

The archives preserve the original run metadata. Publishing through the GitHub API changed commit IDs. The Git tree IDs match for each pair of revisions in the table.

Each ZIP contains a completed run under `results/RUN_ID/`, including the measurements, statistical summaries, validation checks, configuration, environment, Markdown report and ten figures in PNG, SVG and PDF. Intermediate checkpoints are omitted.

From the repository root, extract a run and open the dashboard with the [dashboard dependencies](../../README.md#quick-start) installed.

```bash
python -m zipfile -e docs/results/full.zip .
hmacverify dashboard
```

Choose a different archive to inspect another run. Extract multiple archives to compare them in **Experiment history**. See the [experimental design](../methodology.md) for timing boundaries, units and statistical assumptions.

"""Command-line interface for reproducible HMAC experiments."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from hmacverify.reporting.environment import environment
from hmacverify.reporting.results import write_csv, write_json
from hmacverify.verification.suite import run_checks

app = typer.Typer(no_args_is_help=True, help=__doc__)
console = Console()


@app.callback()
def main() -> None:
    """Check conformance and measure matrix processing costs."""


@app.command("environment")
def show_environment() -> None:
    """Print machine-readable runtime and dependency metadata."""
    typer.echo(json.dumps(environment(), indent=2))


@app.command()
def validate(
    reference: Annotated[
        bool, typer.Option("--reference", help="Check published RFC 4231 tags.")
    ] = False,
    agreement: Annotated[
        bool, typer.Option("--agreement", help="Compare full tags on ordinary and RFC inputs.")
    ] = False,
    matrices: Annotated[
        bool, typer.Option("--matrices", help="Inspect matrices, library inputs and tags.")
    ] = False,
    all_checks: Annotated[bool, typer.Option("--all", help="Run all suites (default).")] = False,
    json_path: Annotated[
        Path | None, typer.Option("--json", help="Write individual assertions as JSON.")
    ] = None,
    csv_path: Annotated[
        Path | None, typer.Option("--csv", help="Write individual assertions as CSV.")
    ] = None,
) -> None:
    """Run selected validation suites and distinguish failures from execution errors."""
    everything = all_checks or not (reference or agreement or matrices)
    if json_path and csv_path and json_path.resolve() == csv_path.resolve():
        raise typer.BadParameter("Choose separate output paths for JSON and CSV")
    try:
        checks = run_checks(
            reference=everything or reference,
            agreement=everything or agreement,
            matrices=everything or matrices,
        )
        rows = [asdict(c) for c in checks]
        if json_path:
            write_json(json_path, rows)
        if csv_path:
            write_csv(csv_path, rows)
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Validation error — {exc}", err=True)
        raise typer.Exit(2) from exc
    table = Table("Check", "Passed", "Failed", "Errors", "Skipped", title="HMACVerify")
    for kind in dict.fromkeys(c.kind for c in checks):
        counts: Counter[str] = Counter(c.status for c in checks if c.kind == kind)
        table.add_row(kind, *(str(counts[s]) for s in ("passed", "failed", "error", "skipped")))
    console.print(table)
    for c in checks:
        if c.status in ("failed", "error"):
            typer.echo(
                f"{c.case} {c.kind} {c.algorithm} {c.implementation} — {c.status} {c.detail}"
                f" | expected {c.expected or '—'} | actual {c.actual or '—'} | peer {c.peer_actual or '—'}",
                err=True,
            )
    if any(c.status == "error" for c in checks):
        raise typer.Exit(2)
    if any(c.status != "passed" for c in checks):
        raise typer.Exit(1)


@app.command()
def benchmark(
    profile: Annotated[str | None, typer.Option(help="quick (default), standard or full")] = None,
    config: Annotated[Path | None, typer.Option(help="Read a custom JSON profile.")] = None,
    resume: Annotated[str | None, typer.Option(help="Continue a saved run by ID.")] = None,
    output: Annotated[Path, typer.Option(help="Experiment directory root.")] = Path("results"),
) -> None:
    """Benchmark both libraries on a reproducible set of numerical matrices."""
    if sum(option is not None for option in (profile, config, resume)) > 1:
        raise typer.BadParameter("Select only one of --profile, --config and --resume")
    try:
        from rich.progress import Progress

        from hmacverify.benchmarks.runner import run_experiment

        with Progress(console=console, disable=not console.is_terminal) as progress:
            task = progress.add_task("Validating", total=None)

            def advance(run_id: str, completed: int, total: int) -> None:
                if completed == 0:
                    progress.console.print(f"Run {run_id}")
                progress.update(
                    task, description="Matrix configurations", completed=completed, total=total
                )

            folder = run_experiment(
                output,
                profile_name=profile or "quick",
                config=config,
                resume=resume,
                progress=advance,
            )
        from hmacverify.reporting.report import build_report

        with console.status("Rendering statistics and publication figures"):
            build_report(folder)
        console.print(f"Saved {folder}")
    except ImportError as exc:
        typer.echo("Install the benchmark extra with pip install '.[benchmark]'", err=True)
        raise typer.Exit(2) from exc
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        typer.echo(f"Experiment error — {exc}", err=True)
        raise typer.Exit(2) from exc


@app.command()
def report(
    run_id: Annotated[
        str | None, typer.Option(help="Completed run ID. Defaults to latest.")
    ] = None,
    output: Annotated[Path, typer.Option(help="Experiment directory root.")] = Path("results"),
) -> None:
    """Regenerate statistics and plots from a completed run without retiming."""
    try:
        from hmacverify.reporting.report import build_report, find_run

        folder = find_run(output, run_id)
        build_report(folder)
        console.print(f"Saved {folder / 'report.md'}")
    except ImportError as exc:
        typer.echo("Install the benchmark extra with pip install '.[benchmark]'", err=True)
        raise typer.Exit(2) from exc
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        typer.echo(f"Report error — {exc}", err=True)
        raise typer.Exit(2) from exc


@app.command()
def dashboard(
    output: Annotated[Path, typer.Option(help="Experiment directory root.")] = Path("results"),
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8501,
) -> None:
    """Serve the local Streamlit dashboard on the loopback interface."""
    import os
    import subprocess
    import sys
    from importlib.util import find_spec

    if find_spec("streamlit") is None or find_spec("plotly") is None:
        typer.echo("Install the dashboard extra with pip install '.[dashboard]'", err=True)
        raise typer.Exit(2)
    script = Path(__file__).parent / "dashboard" / "app.py"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]
    result = subprocess.run(
        command, env={**os.environ, "HMACVERIFY_RESULTS": str(output.resolve())}
    )
    if result.returncode:
        raise typer.Exit(2)

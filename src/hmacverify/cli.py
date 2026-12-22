"""Command-line interface for reproducible HMAC experiments."""

import json

import typer
from rich.console import Console

from hmacverify.reporting.environment import environment

app = typer.Typer(no_args_is_help=True, help=__doc__)
console = Console()


@app.callback()
def main() -> None:
    """Check conformance and measure matrix processing costs."""


@app.command("environment")
def show_environment() -> None:
    """Print machine-readable runtime and dependency metadata."""
    typer.echo(json.dumps(environment(), indent=2))

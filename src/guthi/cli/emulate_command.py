"""guthi emulate: run a scenario's virtual swarm on this machine and print the summary."""

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer

from guthi.emulation.swarm_launcher import SwarmLauncher
from guthi.observability.logging_setup import configure_logging


def run_emulation(
    scenario: Annotated[Path, typer.Argument(help="Scenario YAML, e.g. emulation_small.yaml.")],
    runs_directory: Annotated[
        Path, typer.Option("--runs-dir", help="Where run folders are written.")
    ] = Path("data/runs"),
) -> None:
    """Start a virtual swarm on this machine, run the workload, and save the results."""
    configure_logging("INFO", "launcher")
    launcher = SwarmLauncher(scenario, runs_directory)
    typer.echo(f"guthi emulate: writing {launcher.run_directory}")
    summary = asyncio.run(launcher.run())
    typer.echo(json.dumps(summary, indent=2))
    if not summary["is_overrun_share_acceptable"]:
        typer.echo("warning: overrun share is 5% or more; do not use this run for validation")

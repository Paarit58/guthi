"""guthi simulate: run a scenario in the SimPy simulator and print its metrics."""

import json
from pathlib import Path
from typing import Annotated

import typer

from guthi.simulation.simulation_engine import simulate_scenario
from guthi.simulation.sweep import SIZES, run_sweep

simulate_app = typer.Typer(name="simulate", help="The SimPy simulator.")


@simulate_app.command(name="run")
def run_simulation(
    scenario: Annotated[
        Path, typer.Argument(help="Scenario YAML, e.g. simulation_500_peers.yaml.")
    ],
    seeds: Annotated[int, typer.Option(help="How many seeds to run.")] = 1,
    output: Annotated[Path, typer.Option(help="Where run folders go.")] = Path("data/simulations"),
) -> None:
    """Simulate hundreds of peers in virtual time with recorded answers."""
    metrics = simulate_scenario(scenario, output, seed_count=seeds)
    typer.echo(f"wrote {metrics['run_directory']}")
    typer.echo(json.dumps(metrics["per_seed"], indent=2, default=str))


@simulate_app.command(name="sweep")
def run_simulation_sweep(
    base: Annotated[Path, typer.Argument(help="Base scenario, e.g. simulation_500_peers.yaml.")],
    sizes: Annotated[list[int] | None, typer.Option(help="Peer counts (repeatable).")] = None,
    seeds: Annotated[int, typer.Option(help="Seeds per configuration.")] = 3,
    output: Annotated[Path, typer.Option(help="Sweep folder.")] = Path("data/simulations/sweep"),
) -> None:
    """E3 to E6 and baselines B2 to B4 at every size (step 11)."""
    folder = run_sweep(base, output, seeds, tuple(sizes or SIZES))
    typer.echo(f"wrote {folder}; draw it with: guthi evaluate plot {folder} --with-baselines")

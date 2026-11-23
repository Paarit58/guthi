"""The guthi command group: the entry point for every guthi command."""

from importlib.metadata import version

import typer

from guthi.cli.ask_command import ask_question
from guthi.cli.emulate_command import run_emulation
from guthi.cli.evaluate_command import evaluate_app
from guthi.cli.node_command import run_node
from guthi.cli.simulate_command import simulate_app
from guthi.cli.skills_command import skills_app

app = typer.Typer(name="guthi", help="Guthi: a peer-to-peer swarm of small expert models.")


def _print_version_and_exit(is_requested: bool) -> None:
    """Print the installed guthi version and stop when --version is given."""
    if is_requested:
        typer.echo(f"guthi {version('guthi')}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def run_main(
    is_version_requested: bool = typer.Option(
        False,
        "--version",
        help="Show the guthi version and exit.",
        callback=_print_version_and_exit,
        is_eager=True,
    ),
) -> None:
    """Guthi: a peer-to-peer swarm of small expert models."""


app.command(name="node")(run_node)
app.command(name="ask")(ask_question)
app.command(name="emulate")(run_emulation)
app.add_typer(evaluate_app)
app.add_typer(skills_app)
app.add_typer(simulate_app)

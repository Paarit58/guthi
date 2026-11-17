"""The guthi command group: the entry point for every guthi command."""

from importlib.metadata import version

import typer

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

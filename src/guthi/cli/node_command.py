"""guthi node: run one real node until Ctrl+C."""

import asyncio
import contextlib
import signal
from pathlib import Path
from typing import Annotated, Any

import typer

from guthi.config.settings_loader import load_node_settings
from guthi.observability.logging_setup import configure_logging
from guthi.services.node.node_runtime import NodeRuntime

DEFAULT_CATALOGUE_FILE = Path("catalogue/experts.yaml")


def run_node(
    config: Annotated[Path | None, typer.Option(help="Node settings YAML file.")] = None,
    is_coordinator: Annotated[
        bool | None,
        typer.Option("--coordinator/--no-coordinator", help="Act as coordinator (bootstrap)."),
    ] = None,
    bootstrap: Annotated[
        list[str] | None, typer.Option(help="DHT bootstrap address (repeatable).")
    ] = None,
    region: Annotated[str | None, typer.Option(help="Region id, e.g. ktm.")] = None,
    share: Annotated[str | None, typer.Option(help="yes or no: allow hosting.")] = None,
    port: Annotated[int | None, typer.Option(help="HTTP port.")] = None,
    catalogue: Annotated[
        Path, typer.Option(help="The experts.yaml file.")
    ] = DEFAULT_CATALOGUE_FILE,
) -> None:
    """Run one node: YAML settings, then GUTHI_ variables, then these options."""
    overrides: dict[str, Any] = {}
    if is_coordinator is not None:
        overrides["coordinator"] = is_coordinator
    if bootstrap:
        overrides["bootstrap_addresses"] = bootstrap
    if region is not None:
        overrides["region_id"] = region
    if share is not None:
        if share not in ("yes", "no"):
            raise typer.BadParameter("--share must be yes or no")
        overrides["share"] = share == "yes"
    if port is not None:
        overrides["port"] = port
    settings = load_node_settings(config, overrides)
    configure_logging(settings.logging.level, settings.node_id)
    runtime = NodeRuntime(settings, catalogue)
    typer.echo(f"guthi node starting on {runtime.address} (Ctrl+C to stop)")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_run_until_signalled(runtime))


async def _run_until_signalled(runtime: NodeRuntime) -> None:
    """Run the node; SIGTERM (where the OS supports it) shuts down like Ctrl+C."""
    task = asyncio.current_task()
    assert task is not None
    with contextlib.suppress(NotImplementedError):  # Windows has no loop signal handlers
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    with contextlib.suppress(asyncio.CancelledError):
        await runtime.run_until_stopped()

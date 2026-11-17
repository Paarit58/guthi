"""Run an action every few seconds on a Clock; one failure never stops the loop."""

from collections.abc import Awaitable, Callable

import structlog

from guthi.observability import event_names
from guthi.ports.clock import Clock

logger = structlog.get_logger()


async def run_periodically(
    clock: Clock,
    interval_s: float,
    action: Callable[[], Awaitable[None]],
    name: str,
    should_run_first: bool = False,
) -> None:
    """Call action every interval_s until cancelled; errors are logged and the loop goes on."""
    if not should_run_first:
        await clock.sleep(interval_s)
    while True:
        try:
            await action()
        except Exception as error:  # noqa: BLE001 - one failed beat never stops a node
            logger.warning(event_names.NODE_LOOP_FAILED, loop=name, error=repr(error))
        await clock.sleep(interval_s)

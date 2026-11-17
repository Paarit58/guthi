"""Churn: nodes alternate between online and offline periods drawn from exponentials.

The schedule is computed up front from the scenario seed, so a run can be repeated
exactly; the launcher carries it out by killing and restarting node processes.
"""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from guthi.ports.clock import Clock


class ChurnAction(StrEnum):
    """What happens to a node at one moment."""

    STOP = "stop"  # abrupt: the process is killed without a goodbye
    START = "start"


@dataclass(frozen=True)
class ChurnEvent:
    """One scheduled change, in seconds after the workload starts."""

    at_s: float
    node_name: str
    action: ChurnAction


class ChurnController:
    """Plans and runs the online/offline cycles of the churning nodes."""

    def __init__(
        self, generator: np.random.Generator, mean_online_s: float, mean_offline_s: float
    ) -> None:
        self._generator = generator
        self._mean_online_s = mean_online_s
        self._mean_offline_s = mean_offline_s

    def plan_events(self, node_names: Sequence[str], duration_s: float) -> list[ChurnEvent]:
        """Every node starts online; return all stops and restarts before duration_s."""
        events: list[ChurnEvent] = []
        for node_name in node_names:
            at_s = 0.0
            while True:
                at_s += float(self._generator.exponential(self._mean_online_s))
                if at_s >= duration_s:
                    break
                events.append(ChurnEvent(at_s, node_name, ChurnAction.STOP))
                at_s += float(self._generator.exponential(self._mean_offline_s))
                if at_s >= duration_s:
                    break
                events.append(ChurnEvent(at_s, node_name, ChurnAction.START))
        return sorted(events, key=lambda event: (event.at_s, event.node_name))

    @staticmethod
    async def run_events(
        events: Sequence[ChurnEvent],
        clock: Clock,
        apply_event: Callable[[ChurnEvent], Awaitable[None]],
    ) -> None:
        """Carry out the events at their times (relative to now)."""
        started_s = clock.now_s()
        for event in events:
            wait_s = started_s + event.at_s - clock.now_s()
            if wait_s > 0:
                await clock.sleep(wait_s)
            await apply_event(event)

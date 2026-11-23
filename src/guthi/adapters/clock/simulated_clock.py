"""SimulatedClock: the Clock port backed by a SimPy environment's virtual time."""

from typing import Any


class SimulatedClock:
    """now_s() is the SimPy environment's time; SimPy processes wait with env.timeout."""

    def __init__(self, environment: Any) -> None:
        self._environment = environment

    def now_s(self) -> float:
        """Virtual seconds since the simulation started."""
        return float(self._environment.now)

    async def sleep(self, seconds: float) -> None:
        """Not available: in SimPy a process waits with `yield env.timeout(seconds)`."""
        raise RuntimeError("SimPy processes wait with env.timeout, not Clock.sleep")

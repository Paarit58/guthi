"""Clock: real or simulated time, so the same logic runs live and in simulation."""

from typing import Protocol


class Clock(Protocol):
    """Monotonic seconds and a sleep that follows the same time."""

    def now_s(self) -> float:
        """Return the current time in seconds (monotonic, arbitrary start)."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait the given seconds of this clock's time."""
        ...

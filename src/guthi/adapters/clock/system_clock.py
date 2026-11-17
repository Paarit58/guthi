"""SystemClock: the real monotonic clock of this machine."""

import asyncio
import time


class SystemClock:
    """Clock for real nodes and emulation."""

    def now_s(self) -> float:
        """Return monotonic seconds."""
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        """Wait in real time."""
        await asyncio.sleep(seconds)

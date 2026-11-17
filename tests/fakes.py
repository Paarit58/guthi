"""Test doubles for ports: a clock that never really waits."""

import asyncio


class FakeClock:
    """A Clock whose time only moves when a test or a sleep moves it."""

    def __init__(self, start_s: float = 0.0) -> None:
        self._now_s = start_s
        self.slept_s: list[float] = []

    def now_s(self) -> float:
        return self._now_s

    async def sleep(self, seconds: float) -> None:
        self.slept_s.append(seconds)
        self._now_s += seconds
        await asyncio.sleep(0)  # let other tasks run, as a real sleep would

    def advance(self, seconds: float) -> None:
        self._now_s += seconds


class SteppingClock:
    """A Clock for several concurrent sleepers: time jumps to the next wake-up, in order."""

    def __init__(self, start_s: float = 0.0) -> None:
        self._now_s = start_s
        self._sleepers: list[tuple[float, int, asyncio.Future[None]]] = []
        self._order = 0

    def now_s(self) -> float:
        return self._now_s

    async def sleep(self, seconds: float) -> None:
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._order += 1
        self._sleepers.append((self._now_s + seconds, self._order, future))
        await future

    async def run_until(self, until_s: float) -> None:
        """Wake sleepers in time order until the next wake-up is after until_s."""
        while True:
            for _ in range(20):  # let woken tasks run and register their next sleep
                await asyncio.sleep(0)
            pending = sorted((s for s in self._sleepers if not s[2].done()), key=lambda s: s[:2])
            if not pending or pending[0][0] > until_s:
                return
            wake_s, order, future = pending[0]
            self._sleepers.remove((wake_s, order, future))
            self._now_s = wake_s
            future.set_result(None)

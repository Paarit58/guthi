"""Test doubles for ports: a clock that never really waits."""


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

    def advance(self, seconds: float) -> None:
        self._now_s += seconds

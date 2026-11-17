"""Tests for SystemClock."""

from guthi.adapters.clock.system_clock import SystemClock


async def test_moves_forward_when_sleeping() -> None:
    clock = SystemClock()
    start_s = clock.now_s()

    await clock.sleep(0.01)

    assert clock.now_s() - start_s >= 0.009

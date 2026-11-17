"""Tests for HardwareEmulator: padding and overruns."""

import pytest

from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.emulation.hardware_emulator import HardwareEmulator
from guthi.ports.model_server import GenerateResult

from tests.fakes import FakeClock

RESULT = GenerateResult(text="a", prompt_tokens=1, output_tokens=10, compute_s=2.0)


class SlowServer(ReplayModelServer):
    """Takes `real_s` of clock time but reports compute_s = 2 (another node was busy)."""

    def __init__(self, clock: FakeClock, real_s: float) -> None:
        super().__init__({}, clock, default_result=RESULT.model_copy(update={"compute_s": real_s}))
        self._reported = RESULT

    async def generate(self, *args, **kwargs) -> GenerateResult:  # type: ignore[no-untyped-def]
        await super().generate(*args, **kwargs)
        return self._reported


async def test_pads_a_slow_virtual_machine_to_its_speed() -> None:
    clock = FakeClock()
    emulator = HardwareEmulator(ReplayModelServer({}, clock, default_result=RESULT), clock, 4.0)

    result = await emulator.generate("m", "", "q", 64)

    assert clock.now_s() == pytest.approx(8.0)
    assert result.compute_s == pytest.approx(8.0)
    assert (emulator.request_count, emulator.overrun_count) == (1, 0)


async def test_counts_an_overrun_when_real_time_exceeds_the_target() -> None:
    clock = FakeClock()
    emulator = HardwareEmulator(SlowServer(clock, real_s=5.0), clock, speed_factor=1.0)

    result = await emulator.generate("m", "", "q", 64)

    assert emulator.overrun_count == 1
    assert clock.now_s() == pytest.approx(5.0)  # no padding on top
    assert result.compute_s == pytest.approx(5.0)


async def test_tolerates_small_overheads() -> None:
    clock = FakeClock()
    emulator = HardwareEmulator(SlowServer(clock, real_s=2.05), clock, speed_factor=1.0)

    await emulator.generate("m", "", "q", 64)

    assert emulator.overrun_count == 0
    assert await emulator.loaded_models() == []

"""Tests for EmulatedTransport."""

from typing import Any

import numpy as np
import pytest

from guthi.adapters.transport.emulated_transport import EmulatedTransport
from guthi.domain.errors import DeadlineExceededError
from guthi.domain.models.identifiers import RegionId

from tests.fakes import FakeClock

DELAYS_MS = {(RegionId("ktm"), RegionId("fra")): 180.0}


class EchoTransport:
    def __init__(self) -> None:
        self.calls = 0

    async def call(
        self, target_address: str, path: str, body: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        self.calls += 1
        return {"echo": body}


def make_transport(clock: FakeClock, jitter_ratio: float = 0.0, loss_rate: float = 0.0):  # type: ignore[no-untyped-def]
    inner = EchoTransport()
    transport = EmulatedTransport(
        inner,
        clock,
        own_region_id=RegionId("fra"),
        address_regions={"http://k:1/": RegionId("ktm")},
        round_trip_ms=DELAYS_MS,
        generator=np.random.default_rng(0),
        jitter_ratio=jitter_ratio,
        loss_rate=loss_rate,
    )
    return transport, inner


async def test_waits_half_the_round_trip_each_way_in_either_direction() -> None:
    clock = FakeClock()
    transport, _ = make_transport(clock)

    reply = await transport.call("http://k:1", "/v1/generate", {"a": 1}, timeout_s=5)

    assert reply == {"echo": {"a": 1}}
    assert clock.slept_s == pytest.approx([0.09, 0.09])


async def test_adds_no_delay_for_unknown_addresses() -> None:
    clock = FakeClock()
    transport, _ = make_transport(clock)

    await transport.call("http://elsewhere:2", "/x", {}, timeout_s=5)

    assert clock.now_s() == 0


async def test_jitter_varies_the_delay() -> None:
    clock = FakeClock()
    transport, _ = make_transport(clock, jitter_ratio=0.1)

    for _ in range(20):
        await transport.call("http://k:1", "/x", {}, timeout_s=5)

    assert len(set(clock.slept_s)) > 1
    assert all(delay_s >= 0 for delay_s in clock.slept_s)


async def test_a_lost_call_times_out_without_reaching_the_target() -> None:
    clock = FakeClock()
    transport, inner = make_transport(clock, loss_rate=0.999)

    with pytest.raises(DeadlineExceededError):
        await transport.call("http://k:1", "/x", {}, timeout_s=3)

    assert inner.calls == 0
    assert clock.now_s() == 3

"""EmulatedTransport: add region delay, jitter and loss around real node-to-node calls.

Pure Python, so it behaves the same on macOS, Windows and Linux (no tc or netem).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from guthi.domain.errors import DeadlineExceededError
from guthi.domain.models.identifiers import RegionId
from guthi.ports.clock import Clock
from guthi.ports.transport import Transport

MILLISECONDS_PER_SECOND = 1000.0


class EmulatedTransport:
    """Waits one-way delay plus jitter before sending and again before returning.

    One-way delay is half the round-trip time between this node's region and the target's.
    Jitter is normal with a standard deviation of jitter_ratio x delay. With probability
    loss_rate a call is lost: it waits its timeout and raises DeadlineExceededError.
    """

    def __init__(
        self,
        inner: Transport,
        clock: Clock,
        own_region_id: RegionId,
        address_regions: Mapping[str, RegionId],
        round_trip_ms: Mapping[tuple[RegionId, RegionId], float],
        generator: np.random.Generator,
        jitter_ratio: float = 0.1,
        loss_rate: float = 0.0,
    ) -> None:
        self._inner = inner
        self._clock = clock
        self._own_region_id = own_region_id
        self._address_regions = {a.rstrip("/"): r for a, r in address_regions.items()}
        self._round_trip_ms = round_trip_ms
        self._generator = generator
        self._jitter_ratio = jitter_ratio
        self._loss_rate = loss_rate

    async def call(
        self, target_address: str, path: str, body: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        """Deliver the call with emulated network delay."""
        if self._loss_rate > 0 and self._generator.random() < self._loss_rate:
            await self._clock.sleep(timeout_s)
            raise DeadlineExceededError(f"emulated loss of the call to {target_address}")
        one_way_s = self.find_one_way_delay_s(target_address)
        await self._clock.sleep(self._draw_delay_s(one_way_s))
        reply = await self._inner.call(target_address, path, body, timeout_s)
        await self._clock.sleep(self._draw_delay_s(one_way_s))
        return reply

    def find_one_way_delay_s(self, target_address: str) -> float:
        """Half the region round-trip time; 0 for unknown addresses or regions."""
        target_region_id = self._address_regions.get(target_address.rstrip("/"))
        if target_region_id is None:
            return 0.0
        key = (self._own_region_id, target_region_id)
        reverse = (target_region_id, self._own_region_id)
        round_trip_ms = self._round_trip_ms.get(key, self._round_trip_ms.get(reverse, 0.0))
        return round_trip_ms / 2 / MILLISECONDS_PER_SECOND

    def _draw_delay_s(self, delay_s: float) -> float:
        if delay_s <= 0:
            return 0.0
        jitter_s = self._generator.normal(0.0, self._jitter_ratio * delay_s)
        return max(delay_s + float(jitter_s), 0.0)

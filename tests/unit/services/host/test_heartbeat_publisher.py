"""Tests for HeartbeatPublisher timing on a fake clock."""

import asyncio
from typing import Any

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.services.host.heartbeat_publisher import HeartbeatPublisher

from tests.factories import make_host
from tests.fakes import SteppingClock


class RecordingRegistry(InMemoryRegistry):
    def __init__(self, clock: SteppingClock) -> None:
        super().__init__(clock)
        self.clock = clock
        self.puts: list[tuple[float, str, float]] = []

    async def put(self, key: str, subkey: str, value: dict[str, Any], ttl_s: float) -> None:
        self.puts.append((self.clock.now_s(), key, ttl_s))
        await super().put(key, subkey, value, ttl_s)


class FakeHost:
    def __init__(self, registry: RecordingRegistry) -> None:
        self.registry = registry

    async def publish_announcement(self) -> None:
        await self.registry.put("experts/math", "h", {}, 15)


async def run_for(publisher: HeartbeatPublisher, clock: SteppingClock, until_s: float) -> None:
    """Let the loops run until the clock reaches until_s."""
    task = asyncio.create_task(publisher.run())
    await clock.run_until(until_s)
    task.cancel()


async def test_posts_profile_every_10_s_and_announcement_every_5_s() -> None:
    clock = SteppingClock()
    registry = RecordingRegistry(clock)
    publisher = HeartbeatPublisher(registry, clock, lambda: make_host("h"), FakeHost(registry))  # type: ignore[arg-type]

    await run_for(publisher, clock, until_s=30)

    profile_times = [at for at, key, _ in registry.puts if key == "nodes"]
    expert_times = [at for at, key, _ in registry.puts if key == "experts/math"]
    assert profile_times[:3] == [10, 20, 30]
    assert expert_times[:6] == [5, 10, 15, 20, 25, 30]
    assert {ttl for _, key, ttl in registry.puts if key == "nodes"} == {30}


async def test_client_only_node_posts_only_its_profile() -> None:
    clock = SteppingClock()
    registry = RecordingRegistry(clock)
    publisher = HeartbeatPublisher(registry, clock, lambda: make_host("c"), None)

    await run_for(publisher, clock, until_s=20)

    assert {key for _, key, _ in registry.puts} == {"nodes"}


async def test_keeps_beating_after_a_failed_post() -> None:
    clock = SteppingClock()
    registry = RecordingRegistry(clock)
    failures = {"left": 1}

    def get_profile():  # type: ignore[no-untyped-def]
        if failures["left"]:
            failures["left"] -= 1
            raise RuntimeError("DHT unreachable")
        return make_host("h")

    publisher = HeartbeatPublisher(registry, clock, get_profile, None)

    await run_for(publisher, clock, until_s=30)

    assert [at for at, _, _ in registry.puts][:2] == [20, 30]

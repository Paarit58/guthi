"""Tests for MembershipMonitor: silent hosts are handed to the coordinator."""

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.services.coordinator.membership_monitor import MembershipMonitor

from tests.factories import make_host
from tests.fakes import FakeClock


class FakeCoordinator:
    def __init__(self, host_ids: list[str]) -> None:
        self.hosts = [make_host(node_id) for node_id in host_ids]
        self.left: list[tuple[str, str]] = []

    def list_live_hosts(self):  # type: ignore[no-untyped-def]
        return list(self.hosts)

    async def handle_leave(self, node_id: str, reason: str) -> None:
        self.left.append((node_id, reason))
        self.hosts = [h for h in self.hosts if h.node_id != node_id]


async def test_detects_a_host_within_40_s_of_its_last_heartbeat() -> None:
    clock = FakeClock()
    registry = InMemoryRegistry(clock)
    coordinator = FakeCoordinator(["a", "b"])
    monitor = MembershipMonitor(coordinator, registry, clock)  # type: ignore[arg-type]
    await registry.put("nodes", "a", {}, 30)
    await registry.put("nodes", "b", {}, 30)  # b's last heartbeat, at t = 0

    detected_at_s = None
    for _ in range(10):  # the coordinator checks every 10 s; a keeps beating
        clock.advance(10)
        await registry.put("nodes", "a", {}, 30)
        if await monitor.check_membership():
            detected_at_s = clock.now_s()
            break

    assert coordinator.left == [("b", "silent")]
    assert detected_at_s is not None and detected_at_s <= 40


async def test_gives_a_new_host_a_grace_period() -> None:
    clock = FakeClock()
    registry = InMemoryRegistry(clock)
    coordinator = FakeCoordinator(["new"])
    monitor = MembershipMonitor(coordinator, registry, clock, grace_s=10)  # type: ignore[arg-type]

    assert await monitor.check_membership() == []
    clock.advance(10)
    assert await monitor.check_membership() == ["new"]

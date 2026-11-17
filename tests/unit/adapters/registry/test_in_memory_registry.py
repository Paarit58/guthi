"""Tests for InMemoryRegistry, including expiry on a fake clock."""

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry

from tests.fakes import FakeClock


async def test_returns_entries_until_they_expire() -> None:
    clock = FakeClock()
    registry = InMemoryRegistry(clock)
    await registry.start([])
    await registry.put("experts/math", "node-a", {"queue_length": 0}, ttl_s=15)
    await registry.put("experts/math", "node-b", {"queue_length": 2}, ttl_s=30)

    clock.advance(14.9)
    assert set(await registry.get("experts/math")) == {"node-a", "node-b"}

    clock.advance(0.1)
    assert await registry.get("experts/math") == {"node-b": {"queue_length": 2}}

    clock.advance(20)
    assert await registry.get("experts/math") == {}
    await registry.stop()


async def test_refresh_extends_the_expiry() -> None:
    clock = FakeClock()
    registry = InMemoryRegistry(clock)
    await registry.put("nodes", "node-a", {"v": 1}, ttl_s=30)
    clock.advance(20)
    await registry.put("nodes", "node-a", {"v": 2}, ttl_s=30)
    clock.advance(20)

    assert await registry.get("nodes") == {"node-a": {"v": 2}}


async def test_keeps_keys_apart_and_returns_empty_for_unknown_key() -> None:
    registry = InMemoryRegistry(FakeClock())
    await registry.put("experts/math", "a", {"x": 1}, ttl_s=10)

    assert await registry.get("experts/code") == {}


async def test_stored_values_are_copies() -> None:
    registry = InMemoryRegistry(FakeClock())
    value = {"items": [1]}
    await registry.put("plan", "current", value, ttl_s=10)
    value["items"].append(2)
    read = await registry.get("plan")
    read["current"]["items"].append(3)

    assert await registry.get("plan") == {"current": {"items": [1]}}

"""Tests for HivemindRegistry with two real DHT peers on localhost (marked dht)."""

import asyncio

import pytest

from guthi.adapters.registry.hivemind_registry import HivemindRegistry
from guthi.domain.errors import RegistryError

pytestmark = pytest.mark.dht


async def test_peers_share_entries_and_entries_expire() -> None:
    pytest.importorskip("hivemind")
    first = HivemindRegistry("test-unit", ["/ip4/127.0.0.1/tcp/0"])
    second = HivemindRegistry("test-unit", ["/ip4/127.0.0.1/tcp/0"])
    await first.start([])
    await second.start(first.visible_addresses)
    try:
        await first.put("nodes", "a", {"v": 1}, ttl_s=2)
        await second.put("nodes", "b", {"v": 2}, ttl_s=60)
        assert await second.get("nodes") == {"a": {"v": 1}, "b": {"v": 2}}

        await asyncio.sleep(2.5)
        assert await first.get("nodes") == {"b": {"v": 2}}
        assert await first.get("plan") == {}
    finally:
        await first.stop()
        await second.stop()


async def test_refuses_to_work_before_start() -> None:
    with pytest.raises(RegistryError):
        await HivemindRegistry("x", []).get("nodes")

"""Tests for the registry relay: RelayRegistry talking to the coordinator's relay routes."""

import httpx
import pytest
from fastapi import FastAPI

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.adapters.registry.relay_registry import RelayRegistry
from guthi.api.routes.registry_relay_routes import create_registry_relay_router
from guthi.domain.errors import RegistryError

from tests.fakes import FakeClock


async def test_puts_and_gets_through_the_relay_with_expiry() -> None:
    clock = FakeClock()
    app = FastAPI()
    app.include_router(create_registry_relay_router(InMemoryRegistry(clock)))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
    relay = RelayRegistry(client, "http://coordinator:8100/")
    await relay.start([])

    await relay.put("experts/math", "h1", {"queue_length": 1}, ttl_s=15)
    assert await relay.get("experts/math") == {"h1": {"queue_length": 1}}

    clock.advance(15)
    assert await relay.get("experts/math") == {}
    await relay.stop()


async def test_raises_registry_error_when_relay_is_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    relay = RelayRegistry(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "http://c")

    with pytest.raises(RegistryError):
        await relay.get("nodes")

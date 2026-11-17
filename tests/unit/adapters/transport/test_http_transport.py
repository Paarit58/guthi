"""Tests for HttpTransport with a mocked HTTP layer."""

import httpx
import pytest

from guthi.adapters.transport.http_transport import HttpTransport
from guthi.domain.errors import DeadlineExceededError, ExpertNotLoadedError, TransportError


def make_transport(handler) -> HttpTransport:  # type: ignore[no-untyped-def]
    return HttpTransport(httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_posts_json_and_returns_reply() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "Answer: 4"})

    reply = await make_transport(handler).call("http://host:8100/", "/v1/generate", {"a": 1}, 5)

    assert reply == {"text": "Answer: 4"}
    assert str(seen[0].url) == "http://host:8100/v1/generate"
    assert seen[0].read() == b'{"a":1}'


async def test_raises_expert_not_loaded_on_conflict() -> None:
    transport = make_transport(lambda request: httpx.Response(409, json={"error": "x"}))

    with pytest.raises(ExpertNotLoadedError):
        await transport.call("http://h", "/v1/generate", {}, 5)


async def test_raises_transport_error_with_status_code() -> None:
    transport = make_transport(lambda request: httpx.Response(410, json={"error": "late"}))

    with pytest.raises(TransportError) as error:
        await transport.call("http://h", "/v1/generate", {}, 5)

    assert error.value.status_code == 410


async def test_raises_deadline_exceeded_on_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(DeadlineExceededError):
        await make_transport(handler).call("http://h", "/v1/generate", {}, 0.1)


async def test_raises_transport_error_when_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TransportError) as error:
        await make_transport(handler).call("http://h", "/v1/generate", {}, 5)

    assert error.value.status_code is None


async def test_raises_transport_error_on_non_object_reply() -> None:
    transport = make_transport(lambda request: httpx.Response(200, json=[1, 2]))

    with pytest.raises(TransportError):
        await transport.call("http://h", "/v1/generate", {}, 5)

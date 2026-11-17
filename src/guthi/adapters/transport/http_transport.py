"""HttpTransport: node-to-node calls over HTTP with one shared httpx client."""

from typing import Any

import httpx

from guthi.domain.errors import DeadlineExceededError, ExpertNotLoadedError, TransportError


class HttpTransport:
    """POSTs JSON and maps httpx errors to domain errors."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def call(
        self, target_address: str, path: str, body: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        """Return the JSON reply of POST target_address + path."""
        url = target_address.rstrip("/") + path
        try:
            response = await self._client.post(url, json=body, timeout=timeout_s)
        except httpx.TimeoutException as error:
            raise DeadlineExceededError(f"{url} did not answer within {timeout_s} s") from error
        except httpx.HTTPError as error:
            raise TransportError(f"{url} unreachable: {error}") from error
        if response.status_code == httpx.codes.CONFLICT:
            raise ExpertNotLoadedError(f"{url}: expert not loaded")
        if response.is_error:
            raise TransportError(
                f"{url} replied {response.status_code}: {response.text[:200]}",
                status_code=response.status_code,
            )
        try:
            reply = response.json()
        except ValueError as error:
            raise TransportError(f"{url} replied with invalid JSON") from error
        if not isinstance(reply, dict):
            raise TransportError(f"{url} replied with {type(reply).__name__}, not an object")
        return reply

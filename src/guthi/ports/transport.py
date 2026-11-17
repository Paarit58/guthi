"""Transport: a direct call from one node to another node's HTTP API."""

from typing import Any, Protocol


class Transport(Protocol):
    """Adapters raise DeadlineExceededError on timeout, ExpertNotLoadedError on 409 and
    TransportError (with the status code if any) on any other failure."""

    async def call(
        self, target_address: str, path: str, body: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        """POST body as JSON to target_address + path and return the JSON reply."""
        ...

"""RelayRegistry: a noticeboard kept by the coordinator and reached over HTTP.

A fallback for machines without Hivemind (Windows): same keys and expiry rules, but
central, so it is used only for emulation and tests on one machine.
"""

from typing import Any

import httpx

from guthi.domain.errors import RegistryError

RELAY_TIMEOUT_S = 5.0


class RelayRegistry:
    """Calls /v1/registry/put and /v1/registry/get on the coordinator."""

    def __init__(self, client: httpx.AsyncClient, relay_address: str) -> None:
        self._client = client
        self._relay_address = relay_address.rstrip("/")

    async def start(self, bootstrap_addresses: list[str]) -> None:
        """Nothing to join; the relay is the coordinator."""

    async def put(self, key: str, subkey: str, value: dict[str, Any], ttl_s: float) -> None:
        """Store value on the relay until now + ttl_s."""
        body = {"key": key, "subkey": subkey, "value": value, "ttl_s": ttl_s}
        await self._post("/v1/registry/put", body)

    async def get(self, key: str) -> dict[str, dict[str, Any]]:
        """Return the relay's unexpired entries under key."""
        reply = await self._post("/v1/registry/get", {"key": key})
        entries = reply.get("entries", {})
        return entries if isinstance(entries, dict) else {}

    async def stop(self) -> None:
        """Nothing to leave."""

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(
                self._relay_address + path, json=body, timeout=RELAY_TIMEOUT_S
            )
            response.raise_for_status()
            reply = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise RegistryError(f"registry relay {path} failed: {error!r}") from error
        return reply if isinstance(reply, dict) else {}

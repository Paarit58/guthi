"""Registry: the DHT noticeboard where nodes post their entries with an expiry."""

from typing import Any, Protocol


class Registry(Protocol):
    """Short key names (nodes, experts/<type>, plan, ...); subkeys are usually node ids."""

    async def start(self, bootstrap_addresses: list[str]) -> None:
        """Join the noticeboard through the bootstrap addresses (empty for the first node)."""
        ...

    async def put(self, key: str, subkey: str, value: dict[str, Any], ttl_s: float) -> None:
        """Store value under key/subkey; it disappears after ttl_s unless refreshed."""
        ...

    async def get(self, key: str) -> dict[str, dict[str, Any]]:
        """Return subkey -> value for every unexpired entry under key."""
        ...

    async def stop(self) -> None:
        """Leave the noticeboard."""
        ...

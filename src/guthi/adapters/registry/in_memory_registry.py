"""InMemoryRegistry: a dictionary noticeboard with the same expiry rules as the DHT.

Several nodes in one process share one instance (tests, simulation, Windows CI).
"""

import copy
from typing import Any

from guthi.ports.clock import Clock


class InMemoryRegistry:
    """Entries live until their expiry time on the given clock."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._entries: dict[str, dict[str, tuple[dict[str, Any], float]]] = {}

    async def start(self, bootstrap_addresses: list[str]) -> None:
        """Nothing to join."""

    async def put(self, key: str, subkey: str, value: dict[str, Any], ttl_s: float) -> None:
        """Store a copy of value until now + ttl_s."""
        expires_at_s = self._clock.now_s() + ttl_s
        self._entries.setdefault(key, {})[subkey] = (copy.deepcopy(value), expires_at_s)

    async def get(self, key: str) -> dict[str, dict[str, Any]]:
        """Return copies of the unexpired entries under key and forget expired ones."""
        now_s = self._clock.now_s()
        entries = self._entries.get(key, {})
        for subkey in [s for s, (_, expires_at_s) in entries.items() if expires_at_s <= now_s]:
            del entries[subkey]
        return {subkey: copy.deepcopy(value) for subkey, (value, _) in entries.items()}

    async def stop(self) -> None:
        """Nothing to leave."""

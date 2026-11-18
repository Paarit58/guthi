"""HivemindRegistry: the DHT noticeboard on a real Hivemind DHT.

Short key names get the prefix guthi/<swarm name>/ so test swarms never mix. A key's
entries are Hivemind subkeys, so reading one key lists every node under it. Hivemind's
calls block, so they run in a thread.
"""

import asyncio
from pathlib import Path
from typing import Any

from guthi.domain.errors import RegistryError


class HivemindRegistry:
    """Wraps hivemind.DHT (needs the dht extra; not available on Windows)."""

    def __init__(
        self,
        swarm_name: str,
        listen_addresses: list[str],
        addresses_file: Path | None = None,
    ) -> None:
        self._prefix = f"guthi/{swarm_name}/"
        self._listen_addresses = listen_addresses
        self._addresses_file = addresses_file  # where this node writes its DHT addresses
        self._dht: Any = None

    @property
    def visible_addresses(self) -> list[str]:
        """Multiaddresses other nodes can bootstrap from (empty before start)."""
        if self._dht is None:
            return []
        return [str(address) for address in self._dht.get_visible_maddrs()]

    async def start(self, bootstrap_addresses: list[str]) -> None:
        """Start a DHT peer, joining through the bootstrap addresses if any."""
        try:
            import hivemind
        except ImportError as error:
            raise RegistryError(
                "the hivemind registry needs the dht extra (uv sync --extra dht)"
            ) from error
        try:
            self._dht = await asyncio.to_thread(
                hivemind.DHT,
                initial_peers=bootstrap_addresses or None,
                host_maddrs=self._listen_addresses,
                start=True,
            )
        except Exception as error:  # noqa: BLE001 - hivemind raises many kinds
            raise RegistryError(f"could not start the DHT: {error!r}") from error
        if self._addresses_file is not None:
            self._addresses_file.parent.mkdir(parents=True, exist_ok=True)
            self._addresses_file.write_text("\n".join(self.visible_addresses), encoding="utf-8")

    async def put(self, key: str, subkey: str, value: dict[str, Any], ttl_s: float) -> None:
        """Store value under key/subkey until now + ttl_s (DHT time)."""
        dht = self._require_dht()
        from hivemind.utils import get_dht_time

        try:
            await asyncio.to_thread(
                dht.store,
                self._prefix + key,
                value,
                expiration_time=get_dht_time() + ttl_s,
                subkey=subkey,
            )
        except Exception as error:  # noqa: BLE001
            raise RegistryError(f"DHT store of {key} failed: {error!r}") from error

    async def get(self, key: str) -> dict[str, dict[str, Any]]:
        """Return subkey -> value for the unexpired entries under key."""
        dht = self._require_dht()
        from hivemind.utils import get_dht_time

        try:
            found = await asyncio.to_thread(dht.get, self._prefix + key, latest=True)
        except Exception as error:  # noqa: BLE001
            raise RegistryError(f"DHT get of {key} failed: {error!r}") from error
        if found is None or not isinstance(found.value, dict):
            return {}
        now = get_dht_time()
        return {
            str(subkey): entry.value
            for subkey, entry in found.value.items()
            if entry.expiration_time > now and isinstance(entry.value, dict)
        }

    async def stop(self) -> None:
        """Leave the DHT; this node's entries then expire by themselves."""
        if self._dht is not None:
            dht, self._dht = self._dht, None
            await asyncio.to_thread(dht.shutdown)

    def _require_dht(self) -> Any:
        if self._dht is None:
            raise RegistryError("the DHT has not been started")
        return self._dht

"""Keep this node's DHT entries fresh: nodes/<id> every 10 s, experts/<type>/<id> every 5 s."""

import asyncio
from collections.abc import Callable

from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.registry_keys import (
    EXPERT_ANNOUNCEMENT_REFRESH_S,
    NODE_PROFILE_REFRESH_S,
    NODE_PROFILE_TTL_S,
    NODES_KEY,
)
from guthi.ports.clock import Clock
from guthi.ports.registry import Registry
from guthi.services.host.host_service import HostService
from guthi.services.node.periodic_runner import run_periodically


class HeartbeatPublisher:
    """Every node posts its profile; a host also announces its loaded expert."""

    def __init__(
        self,
        registry: Registry,
        clock: Clock,
        get_profile: Callable[[], NodeProfile],
        host_service: HostService | None,
    ) -> None:
        self._registry = registry
        self._clock = clock
        self._get_profile = get_profile
        self._host_service = host_service

    async def publish_node_profile(self) -> None:
        """Post nodes/<id> (expires after 30 s)."""
        profile = self._get_profile()
        await self._registry.put(
            NODES_KEY, profile.node_id, profile.model_dump(mode="json"), NODE_PROFILE_TTL_S
        )

    async def run(self) -> None:
        """Run both heartbeats until cancelled."""
        loops = [
            run_periodically(
                self._clock, NODE_PROFILE_REFRESH_S, self.publish_node_profile, "node_profile"
            )
        ]
        if self._host_service is not None:
            loops.append(
                run_periodically(
                    self._clock,
                    EXPERT_ANNOUNCEMENT_REFRESH_S,
                    self._host_service.publish_announcement,
                    "expert_announcement",
                )
            )
        await asyncio.gather(*loops)

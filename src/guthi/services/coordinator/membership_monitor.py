"""Notice hosts that went silent: a host missing from nodes/* has departed."""

from guthi.domain.models.identifiers import NodeId
from guthi.domain.registry_keys import NODE_PROFILE_REFRESH_S, NODES_KEY
from guthi.ports.clock import Clock
from guthi.ports.registry import Registry
from guthi.services.coordinator.coordinator_service import DEPARTURE_SILENT, CoordinatorService


class MembershipMonitor:
    """Reads the node list every 10 s and hands departures to the coordinator for repair.

    A host's profile expires 30 s after its last heartbeat, so a closed laptop is noticed
    within about 40 s. Hosts seen for less than grace_s are not judged yet (DHT lag).
    """

    def __init__(
        self,
        coordinator: CoordinatorService,
        registry: Registry,
        clock: Clock,
        grace_s: float = NODE_PROFILE_REFRESH_S,
    ) -> None:
        self._coordinator = coordinator
        self._registry = registry
        self._clock = clock
        self._grace_s = grace_s
        self._first_seen_s: dict[NodeId, float] = {}

    async def check_membership(self) -> list[NodeId]:
        """Treat silent hosts as departed; return their ids."""
        now_s = self._clock.now_s()
        online = set(await self._registry.get(NODES_KEY))
        departed: list[NodeId] = []
        known_ids = {host.node_id for host in self._coordinator.list_live_hosts()}
        for node_id in known_ids:
            first_seen_s = self._first_seen_s.setdefault(node_id, now_s)
            if node_id not in online and now_s - first_seen_s >= self._grace_s:
                departed.append(node_id)
        for node_id in list(self._first_seen_s):
            if node_id not in known_ids or node_id in departed:
                del self._first_seen_s[node_id]
        for node_id in departed:
            await self._coordinator.handle_leave(node_id, reason=DEPARTURE_SILENT)
        return departed

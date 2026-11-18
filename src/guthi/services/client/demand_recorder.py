"""Count the expert types this client asked for, and post the last 5 minutes as stats/<id>."""

from collections import deque

from guthi.domain.models.demand_stats import DemandStats
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.registry_keys import STATS_KEY, STATS_TTL_S
from guthi.ports.clock import Clock
from guthi.ports.registry import Registry

DEMAND_WINDOW_S = 300.0  # each post covers the last 5 minutes


class DemandRecorder:
    """Placement adds copies where demand per copy is highest; this feeds that demand."""

    def __init__(
        self, node_id: NodeId, region_id: RegionId, registry: Registry, clock: Clock
    ) -> None:
        self._node_id = node_id
        self._region_id = region_id
        self._registry = registry
        self._clock = clock
        self._asked: deque[tuple[float, ExpertTypeId]] = deque()

    def record_question(self, expert_type_ids: list[ExpertTypeId]) -> None:
        """Remember that one question selected these expert types."""
        now_s = self._clock.now_s()
        self._asked.extend((now_s, expert_type_id) for expert_type_id in expert_type_ids)

    def build_stats(self) -> DemandStats:
        """Questions per type in the last 5 minutes."""
        cutoff_s = self._clock.now_s() - DEMAND_WINDOW_S
        while self._asked and self._asked[0][0] < cutoff_s:
            self._asked.popleft()
        counts: dict[ExpertTypeId, int] = {}
        for _, expert_type_id in self._asked:
            counts[expert_type_id] = counts.get(expert_type_id, 0) + 1
        return DemandStats(
            node_id=self._node_id, region_id=self._region_id, questions_per_type=counts
        )

    async def publish_stats(self) -> None:
        """Post stats/<id> (expires after 90 s)."""
        await self._registry.put(
            STATS_KEY, self._node_id, self.build_stats().model_dump(mode="json"), STATS_TTL_S
        )

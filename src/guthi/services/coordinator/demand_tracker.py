"""Sum the clients' demand stats per region and expert type."""

import structlog
from pydantic import ValidationError

from guthi.domain.models.demand_stats import DemandStats
from guthi.domain.models.identifiers import ExpertTypeId, RegionId
from guthi.domain.registry_keys import STATS_KEY
from guthi.ports.registry import Registry

logger = structlog.get_logger()


class DemandTracker:
    """Reads stats/* from the registry; each entry covers one client's last 5 minutes."""

    def __init__(self, registry: Registry) -> None:
        self._registry = registry

    async def compute_demand(self) -> dict[tuple[RegionId, ExpertTypeId], int]:
        """Return questions per (region, type), summed over all clients' current stats."""
        demand: dict[tuple[RegionId, ExpertTypeId], int] = {}
        for subkey, value in (await self._registry.get(STATS_KEY)).items():
            try:
                stats = DemandStats.model_validate(value)
            except ValidationError:
                logger.warning("coordinator.stats.skipped", subkey=subkey)
                continue
            for expert_type_id, count in stats.questions_per_type.items():
                key = (stats.region_id, expert_type_id)
                demand[key] = demand.get(key, 0) + count
        return demand

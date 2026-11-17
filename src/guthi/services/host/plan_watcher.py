"""The host's safety net: read the plan every 15 s and apply a missed assignment."""

import structlog
from pydantic import ValidationError

from guthi.domain.models.placement_plan import PlacementPlan
from guthi.domain.registry_keys import CURRENT_SUBKEY, PLAN_KEY
from guthi.ports.registry import Registry
from guthi.services.host.host_service import HostService

logger = structlog.get_logger()


class PlanWatcher:
    """Applies a newer plan's assignment for this host if /v1/assign never arrived."""

    def __init__(self, registry: Registry, host_service: HostService) -> None:
        self._registry = registry
        self._host_service = host_service

    async def check_plan(self) -> None:
        """Read the plan; apply this host's assignment if the plan is newer and differs."""
        raw_plan = (await self._registry.get(PLAN_KEY)).get(CURRENT_SUBKEY)
        if raw_plan is None:
            return
        try:
            plan = PlacementPlan.model_validate(raw_plan)
        except ValidationError:
            logger.warning("host.plan.skipped")
            return
        if plan.version <= self._host_service.plan_version:
            return
        assignment = next(
            (a for a in plan.assignments if a.node_id == self._host_service.node_id), None
        )
        if assignment is None or assignment == self._host_service.assignment:
            return
        logger.info("host.plan.applied", plan_version=plan.version)
        await self._host_service.apply_assignment(assignment, plan.version)

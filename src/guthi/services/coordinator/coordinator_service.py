"""The coordinator's workflow: place joining hosts, repair after departures, publish the plan."""

import asyncio
from typing import Any

import structlog

from guthi.domain.errors import GuthiError
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment, PlacementPlan
from guthi.domain.models.skill_profile import SkillProfile
from guthi.domain.placement.missing_type_finder import MissingTypeFinder
from guthi.domain.placement.placement_policy import PlacementPolicy, SwarmState
from guthi.domain.placement.repair_planner import RepairPlanner
from guthi.domain.registry_keys import (
    COORDINATOR_KEY,
    COORDINATOR_TTL_S,
    CURRENT_SUBKEY,
    PLAN_KEY,
    PLAN_TTL_S,
    SKILLS_TTL_S,
    build_skills_key,
)
from guthi.observability import event_names
from guthi.ports.registry import Registry
from guthi.ports.transport import Transport
from guthi.services.coordinator.demand_tracker import DemandTracker

ASSIGN_TIMEOUT_S = 10.0  # the host replies at once and loads in the background
DEPARTURE_ANNOUNCED = "leave"  # the host called POST /v1/leave
DEPARTURE_SILENT = "silent"  # its node profile expired

logger = structlog.get_logger()


class CoordinatorService:
    """Acts on joins and departures only: no periodic global replan in the MVP."""

    def __init__(
        self,
        node_id: NodeId,
        address: str,
        policy: PlacementPolicy,
        repair_planner: RepairPlanner,
        missing_type_finder: MissingTypeFinder,
        demand_tracker: DemandTracker,
        registry: Registry,
        transport: Transport,
        region_delays_ms: dict[tuple[RegionId, RegionId], float] | None = None,
        skill_profiles: dict[ExpertTypeId, SkillProfile] | None = None,
    ) -> None:
        self._skill_profiles = skill_profiles  # research layer; MVP policies ignore them
        self._node_id = node_id
        self._address = address
        self._policy = policy
        self._repair_planner = repair_planner
        self._missing_type_finder = missing_type_finder
        self._demand_tracker = demand_tracker
        self._registry = registry
        self._transport = transport
        self._region_delays_ms = region_delays_ms or {}
        self._plan = PlacementPlan(version=0, assignments=[])
        self._hosts: dict[NodeId, NodeProfile] = {}
        self._lock = asyncio.Lock()

    @property
    def plan(self) -> PlacementPlan:
        """The current placement plan."""
        return self._plan

    def list_live_hosts(self) -> list[NodeProfile]:
        """The hosts the coordinator believes are online."""
        return list(self._hosts.values())

    async def handle_join(self, host: NodeProfile) -> Assignment | None:
        """Register a joining host and return its assignment (None: stay client-only)."""
        async with self._lock:
            self._hosts.pop(host.node_id, None)
            swarm = await self._build_swarm_state(self._without_node(self._plan, host.node_id))
            assignment = self._policy.assign_joining_host(host, swarm)
            self._hosts[host.node_id] = host
            assignments = [a for a in self._plan.assignments if a.node_id != host.node_id]
            if assignment is not None:
                assignments.append(assignment)
            await self._update_plan(assignments)
            logger.info(
                event_names.COORDINATOR_HOST_JOINED,
                joined_node_id=host.node_id,
                expert_type_id=assignment.expert_type_id if assignment else None,
                plan_version=self._plan.version,
            )
            return assignment

    async def handle_leave(self, node_id: NodeId, reason: str = DEPARTURE_ANNOUNCED) -> None:
        """Remove a departed host; repair if it held its region's only copy of a type.

        reason is DEPARTURE_ANNOUNCED (POST /v1/leave) or DEPARTURE_SILENT (heartbeats stopped).
        """
        async with self._lock:
            departed = self._hosts.pop(node_id, None)
            if departed is None:
                return
            swarm = await self._build_swarm_state(self._plan)
            decision = self._repair_planner.plan_repair(departed, swarm)
            repaired = self._repair_planner.apply_repair(self._plan, decision)
            await self._update_plan(list(repaired.assignments), version=repaired.version)
            logger.info(
                event_names.COORDINATOR_HOST_DEPARTED,
                departed_node_id=node_id,
                reason=reason,
                reassigned=[a.node_id for a in decision.assignments],
                plan_version=self._plan.version,
            )
            plan_version = self._plan.version
        await asyncio.gather(
            *(self._send_assignment(a, plan_version) for a in decision.assignments)
        )

    async def publish_plan(self) -> None:
        """Post the plan to the registry (on change, and every 30 s from step 6)."""
        await self._registry.put(
            PLAN_KEY, CURRENT_SUBKEY, self._plan.model_dump(mode="json"), PLAN_TTL_S
        )
        logger.debug(event_names.COORDINATOR_PLAN_PUBLISHED, plan_version=self._plan.version)

    async def publish_coordinator_entry(self) -> None:
        """Post this coordinator's address so hosts know where to join."""
        value: dict[str, Any] = {"node_id": self._node_id, "address": self._address}
        await self._registry.put(COORDINATOR_KEY, CURRENT_SUBKEY, value, COORDINATOR_TTL_S)

    async def publish_skill_profiles(self) -> None:
        """Post every skill profile under skills/<type> (research layer)."""
        for expert_type_id, profile in (self._skill_profiles or {}).items():
            await self._registry.put(
                build_skills_key(expert_type_id),
                CURRENT_SUBKEY,
                profile.model_dump(mode="json"),
                SKILLS_TTL_S,
            )

    async def _update_plan(self, assignments: list[Assignment], version: int | None = None) -> None:
        """Store the next plan version with fresh missing types, then publish it."""
        next_version = version if version is not None else self._plan.version + 1
        draft = PlacementPlan(version=next_version, assignments=assignments)
        missing = self._missing_type_finder.find_missing_types(await self._build_swarm_state(draft))
        self._plan = PlacementPlan(version=next_version, assignments=assignments, missing=missing)
        await self.publish_plan()

    async def _build_swarm_state(self, plan: PlacementPlan) -> SwarmState:
        return SwarmState(
            plan=plan,
            live_hosts=list(self._hosts.values()),
            demand=await self._demand_tracker.compute_demand(),
            region_delays_ms=self._region_delays_ms,
            skill_profiles=self._skill_profiles,
        )

    async def _send_assignment(self, assignment: Assignment, plan_version: int) -> None:
        """Push one assignment to its host; on failure the host's plan check catches up."""
        host = self._hosts.get(assignment.node_id)
        if host is None:
            return
        body = {"assignment": assignment.model_dump(mode="json"), "plan_version": plan_version}
        try:
            await self._transport.call(host.address, "/v1/assign", body, ASSIGN_TIMEOUT_S)
        except GuthiError as error:
            logger.warning(
                event_names.COORDINATOR_ASSIGN_FAILED,
                target_node_id=assignment.node_id,
                error=str(error),
            )

    @staticmethod
    def _without_node(plan: PlacementPlan, node_id: NodeId) -> PlacementPlan:
        return plan.model_copy(
            update={"assignments": [a for a in plan.assignments if a.node_id != node_id]}
        )

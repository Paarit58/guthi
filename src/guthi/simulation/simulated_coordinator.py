"""The coordinator in virtual time: the same placement policy, repair planner and
missing-type rule as the real one; departures are noticed through expired DHT entries."""

from collections import deque
from collections.abc import Callable

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment, PlacementPlan
from guthi.domain.models.skill_profile import SkillProfile
from guthi.domain.placement.missing_type_finder import MissingTypeFinder
from guthi.domain.placement.placement_policy import PlacementPolicy, SwarmState
from guthi.domain.placement.repair_planner import RepairPlanner
from guthi.domain.registry_keys import NODE_PROFILE_REFRESH_S, NODES_KEY
from guthi.simulation.coroutine_runner import run_without_waiting

DEMAND_WINDOW_S = 300.0  # what clients post: their last 5 minutes (decisions D26)


class SimulatedCoordinator:
    """Keeps the plan; send_assignment(assignment) is how it reaches a host."""

    def __init__(
        self,
        policy: PlacementPolicy,
        repair_planner: RepairPlanner,
        missing_type_finder: MissingTypeFinder,
        registry: InMemoryRegistry,
        region_delays_ms: dict[tuple[RegionId, RegionId], float],
        send_assignment: Callable[[Assignment], None],
        skill_profiles: dict[ExpertTypeId, SkillProfile] | None = None,
    ) -> None:
        self._policy = policy
        self._repair_planner = repair_planner
        self._missing_type_finder = missing_type_finder
        self._registry = registry
        self._region_delays_ms = region_delays_ms
        self._send_assignment = send_assignment
        self._skill_profiles = skill_profiles
        self.plan = PlacementPlan(version=0, assignments=[])
        self._hosts: dict[NodeId, NodeProfile] = {}
        self._first_seen_s: dict[NodeId, float] = {}
        self._demand: deque[tuple[float, RegionId, ExpertTypeId]] = deque()
        self.departures_detected = 0
        self.repairs = 0
        self.plan_changes = 0

    def record_demand(self, now_s: float, region_id: RegionId, types: list[ExpertTypeId]) -> None:
        """Clients' demand stats (what they post every 30 s)."""
        self._demand.extend((now_s, region_id, expert_type_id) for expert_type_id in types)

    def handle_join(self, host: NodeProfile, now_s: float) -> Assignment | None:
        """Place a joining host with the policy; returns its assignment."""
        self._hosts.pop(host.node_id, None)
        without = [a for a in self.plan.assignments if a.node_id != host.node_id]
        swarm = self._build_swarm(
            PlacementPlan(version=self.plan.version, assignments=without), now_s
        )
        assignment = self._policy.assign_joining_host(host, swarm)
        self._hosts[host.node_id] = host
        self._first_seen_s[host.node_id] = now_s
        self._update_plan(without + ([assignment] if assignment else []), now_s)
        return assignment

    def check_membership(self, now_s: float) -> None:
        """Every 10 s: hosts missing from nodes/* have departed; repair real gaps."""
        online = set(run_without_waiting(self._registry.get(NODES_KEY)))
        for node_id in list(self._hosts):
            is_judged = now_s - self._first_seen_s.get(node_id, now_s) >= NODE_PROFILE_REFRESH_S
            if node_id not in online and is_judged:
                self._handle_departure(node_id, now_s)

    def _handle_departure(self, node_id: NodeId, now_s: float) -> None:
        departed = self._hosts.pop(node_id)
        self._first_seen_s.pop(node_id, None)
        self.departures_detected += 1
        decision = self._repair_planner.plan_repair(departed, self._build_swarm(self.plan, now_s))
        repaired = self._repair_planner.apply_repair(self.plan, decision)
        self._update_plan(list(repaired.assignments), now_s, version=repaired.version)
        if decision.assignments:
            self.repairs += 1
        for assignment in decision.assignments:
            self._send_assignment(assignment)

    def _update_plan(
        self, assignments: list[Assignment], now_s: float, version: int | None = None
    ) -> None:
        next_version = version if version is not None else self.plan.version + 1
        draft = PlacementPlan(version=next_version, assignments=assignments)
        missing = self._missing_type_finder.find_missing_types(self._build_swarm(draft, now_s))
        self.plan = PlacementPlan(version=next_version, assignments=assignments, missing=missing)
        self.plan_changes += 1

    def _build_swarm(self, plan: PlacementPlan, now_s: float) -> SwarmState:
        while self._demand and self._demand[0][0] < now_s - DEMAND_WINDOW_S:
            self._demand.popleft()
        demand: dict[tuple[RegionId, ExpertTypeId], int] = {}
        for _, region_id, expert_type_id in self._demand:
            demand[(region_id, expert_type_id)] = demand.get((region_id, expert_type_id), 0) + 1
        return SwarmState(
            plan=plan,
            live_hosts=list(self._hosts.values()),
            demand=demand,
            region_delays_ms=self._region_delays_ms,
            skill_profiles=self._skill_profiles,
        )

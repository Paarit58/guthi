"""The interface every placement policy shares, and the swarm state it decides from."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment, PlacementPlan
from guthi.domain.models.skill_profile import SkillProfile


@dataclass(frozen=True)
class SwarmState:
    """What the coordinator knows when it places or repairs.

    Each host runs one expert model at a time; plan assignments of hosts that are not in
    live_hosts are ignored. Skill profiles and reliability are research-layer inputs;
    GapFillingPolicy and RandomPolicy ignore them.
    """

    plan: PlacementPlan
    live_hosts: Sequence[NodeProfile]
    demand: dict[tuple[RegionId, ExpertTypeId], int]  # questions in the demand window
    region_delays_ms: dict[tuple[RegionId, RegionId], float]  # round-trip times
    reliability: dict[NodeId, float] | None = field(default=None)  # research layer
    skill_profiles: dict[ExpertTypeId, SkillProfile] | None = field(default=None)  # research

    def list_live_assignments(self) -> list[Assignment]:
        """Return the plan's assignments that belong to live hosts."""
        live_node_ids = {host.node_id for host in self.live_hosts}
        return [a for a in self.plan.assignments if a.node_id in live_node_ids]

    def find_region_of(self, node_id: NodeId) -> RegionId | None:
        """Return the region of a live host, or None if it is not live."""
        for host in self.live_hosts:
            if host.node_id == node_id:
                return host.region_id
        return None

    def count_copies(self, expert_type_id: ExpertTypeId, region_id: RegionId) -> int:
        """Return how many live hosts in the region run this type."""
        return sum(
            1
            for assignment in self.list_live_assignments()
            if assignment.expert_type_id == expert_type_id
            and self.find_region_of(assignment.node_id) == region_id
        )

    def count_model_copies(
        self, expert_type_id: ExpertTypeId, ollama_model: str, region_id: RegionId
    ) -> int:
        """Return how many live hosts in the region run this exact model as this type (the
        same model as a combiner is not a copy of it as an expert)."""
        return sum(
            1
            for assignment in self.list_live_assignments()
            if assignment.expert_type_id == expert_type_id
            and assignment.ollama_model == ollama_model
            and self.find_region_of(assignment.node_id) == region_id
        )

    def find_round_trip_ms(self, from_region_id: RegionId, to_region_id: RegionId) -> float:
        """Return the round-trip time between two regions in either direction; inf if unknown."""
        if from_region_id == to_region_id:
            return 0.0
        for key in ((from_region_id, to_region_id), (to_region_id, from_region_id)):
            if key in self.region_delays_ms:
                return self.region_delays_ms[key]
        return float("inf")


class PlacementPolicy(Protocol):
    """Decides which expert a joining host runs; experiments switch policy by name."""

    name: str

    def assign_joining_host(self, host: NodeProfile, swarm: SwarmState) -> Assignment | None:
        """Return the joining host's assignment, or None to keep it client-only."""
        ...

    def rebalance(self, swarm: SwarmState) -> list[Assignment]:
        """Return assignments to change in a periodic replan; MVP policies return []."""
        ...

"""Decide how to replace a departed host's expert when it held its region's only copy."""

from dataclasses import dataclass, field

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_type import ExpertType, ExpertVariant
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment, PlacementPlan
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.placement_policy import SwarmState


@dataclass(frozen=True)
class RepairDecision:
    """New assignments (each replaces the host's current one) and types now missing."""

    departed_node_id: NodeId
    assignments: list[Assignment] = field(default_factory=list)
    missing: dict[RegionId, list[ExpertTypeId]] = field(default_factory=dict)


class RepairPlanner:
    """Repairs only real gaps: no full reshuffle on every departure.

    A replacement is looked for in the departed host's region first, then in other regions
    from nearest to farthest. Within a region an idle host that fits is preferred, then a
    host whose current type has another copy in its region (so moving it opens no new gap).

    With is_model_aware (team-coverage placement, D74) a gap is a missing *model*: the
    departed model is replaced by the same model although another model of its type remains,
    and a host may be moved only if its own model has another copy in the region.
    """

    def __init__(
        self, catalogue: ExpertCatalogue, fit_checker: FitChecker, is_model_aware: bool = False
    ) -> None:
        self._catalogue = catalogue
        self._fit_checker = fit_checker
        self._is_model_aware = is_model_aware

    def plan_repair(self, departed_host: NodeProfile, swarm: SwarmState) -> RepairDecision:
        """Return what to do now that departed_host has left (it must not be in live_hosts)."""
        region_id = departed_host.region_id
        assignments: list[Assignment] = []
        missing: dict[RegionId, list[ExpertTypeId]] = {}
        used_node_ids: set[NodeId] = set()

        for departed in self._list_assignments_of(departed_host.node_id, swarm.plan):
            if self._count_copies(departed, region_id, swarm) > 0:
                continue
            expert_type = self._catalogue.get_expert_type(departed.expert_type_id)
            replacement = self._find_replacement(
                expert_type, departed.ollama_model, region_id, swarm, used_node_ids
            )
            if replacement is None:
                missing.setdefault(region_id, []).append(departed.expert_type_id)
            else:
                assignments.append(replacement)
                used_node_ids.add(replacement.node_id)

        return RepairDecision(
            departed_node_id=departed_host.node_id, assignments=assignments, missing=missing
        )

    def apply_repair(self, plan: PlacementPlan, decision: RepairDecision) -> PlacementPlan:
        """Return the next plan: departed host removed, replacements applied, missing merged."""
        replaced_node_ids = {a.node_id for a in decision.assignments}
        kept = [
            a
            for a in plan.assignments
            if a.node_id != decision.departed_node_id and a.node_id not in replaced_node_ids
        ]
        missing = {region: list(types) for region, types in plan.missing.items()}
        for region_id, expert_type_ids in decision.missing.items():
            region_missing = missing.setdefault(region_id, [])
            region_missing.extend(t for t in expert_type_ids if t not in region_missing)
        return PlacementPlan(
            version=plan.version + 1,
            assignments=kept + decision.assignments,
            missing=missing,
        )

    def _count_copies(self, assignment: Assignment, region_id: RegionId, swarm: SwarmState) -> int:
        """Live copies in the region of the assignment's model (model-aware) or type."""
        if self._is_model_aware:
            return swarm.count_model_copies(
                assignment.expert_type_id, assignment.ollama_model, region_id
            )
        return swarm.count_copies(assignment.expert_type_id, region_id)

    def _choose_variant(
        self, host: NodeProfile, expert_type: ExpertType, departed_model: str
    ) -> ExpertVariant | None:
        """The departed model itself (model-aware) or the largest variant that fits."""
        if not self._is_model_aware:
            return self._fit_checker.find_largest_fitting_variant(host, expert_type)
        for variant in expert_type.variants:
            if variant.ollama_model == departed_model:
                return variant if self._fit_checker.can_run(host, expert_type, variant) else None
        return None

    def _find_replacement(
        self,
        expert_type: ExpertType,
        departed_model: str,
        home_region_id: RegionId,
        swarm: SwarmState,
        used_node_ids: set[NodeId],
    ) -> Assignment | None:
        """The best host for the type, home region first, then by round-trip time."""
        other_region_ids = sorted(
            {host.region_id for host in swarm.live_hosts} - {home_region_id},
            key=lambda other: (swarm.find_round_trip_ms(home_region_id, other), other),
        )
        assigned_of = {a.node_id: a for a in swarm.list_live_assignments()}
        for region_id in [home_region_id, *other_region_ids]:
            idle: list[tuple[float, NodeId, Assignment]] = []
            movable: list[tuple[float, NodeId, Assignment]] = []
            for host in swarm.live_hosts:
                if host.region_id != region_id or host.node_id in used_node_ids:
                    continue
                variant = self._choose_variant(host, expert_type, departed_model)
                if variant is None:
                    continue
                candidate = (
                    self._fit_checker.estimate_answer_time_s(host, expert_type, variant),
                    host.node_id,
                    Assignment(
                        node_id=host.node_id,
                        expert_type_id=expert_type.expert_type_id,
                        ollama_model=variant.ollama_model,
                    ),
                )
                current = assigned_of.get(host.node_id)
                if current is None:
                    idle.append(candidate)
                elif self._count_copies(current, region_id, swarm) > 1:
                    movable.append(candidate)
            for candidates in (idle, movable):
                if candidates:
                    return min(candidates, key=lambda item: (item[0], item[1]))[2]
        return None

    @staticmethod
    def _list_assignments_of(node_id: NodeId, plan: PlacementPlan) -> list[Assignment]:
        """The plan's assignments of one host."""
        return [a for a in plan.assignments if a.node_id == node_id]

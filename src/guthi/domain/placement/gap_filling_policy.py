"""The MVP placement rule: combiners first, then gaps in the region, then copies by demand."""

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_type import ExpertType
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.placement_policy import SwarmState


class GapFillingPolicy:
    """Every region gets every expert type once, the swarm gets enough combiners, and extra
    copies go where demand per copy is highest. Always the largest variant that fits."""

    name = "gap_filling"

    def __init__(
        self, catalogue: ExpertCatalogue, fit_checker: FitChecker, combiners_required: int = 2
    ) -> None:
        self._catalogue = catalogue
        self._fit_checker = fit_checker
        self._combiners_required = combiners_required

    def assign_joining_host(self, host: NodeProfile, swarm: SwarmState) -> Assignment | None:
        """Return the joining host's assignment, or None when nothing fits it."""
        live_assignments = swarm.list_live_assignments()
        combiner_ids = {t.expert_type_id for t in self._catalogue.list_combiners()}
        combiner_count = sum(1 for a in live_assignments if a.expert_type_id in combiner_ids)

        if combiner_count < self._combiners_required:
            for combiner in self._catalogue.list_combiners():
                assignment = self._assign_if_fits(host, combiner)
                if assignment is not None:
                    return assignment

        experts = self._catalogue.list_experts()
        for expert in experts:
            if swarm.count_copies(expert.expert_type_id, host.region_id) == 0:
                assignment = self._assign_if_fits(host, expert)
                if assignment is not None:
                    return assignment

        best_assignment: Assignment | None = None
        best_demand_per_copy = -1.0
        for expert in experts:
            assignment = self._assign_if_fits(host, expert)
            if assignment is None:
                continue
            demand = swarm.demand.get((host.region_id, expert.expert_type_id), 0)
            copies = swarm.count_copies(expert.expert_type_id, host.region_id)
            demand_per_copy = demand / (copies + 1)
            if demand_per_copy > best_demand_per_copy:  # ties keep catalogue order
                best_assignment, best_demand_per_copy = assignment, demand_per_copy
        return best_assignment

    def rebalance(self, swarm: SwarmState) -> list[Assignment]:
        """The MVP never reshuffles; only real gaps are repaired."""
        return []

    def _assign_if_fits(self, host: NodeProfile, expert_type: ExpertType) -> Assignment | None:
        """An assignment of the largest fitting variant, or None."""
        variant = self._fit_checker.find_largest_fitting_variant(host, expert_type)
        if variant is None:
            return None
        return Assignment(
            node_id=host.node_id,
            expert_type_id=expert_type.expert_type_id,
            ollama_model=variant.ollama_model,
        )

"""Find expert types that no live host in a region runs or could run (plan.missing)."""

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.identifiers import ExpertTypeId, RegionId
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.placement_policy import SwarmState


class MissingTypeFinder:
    """Lists, per region with live hosts, the expert types users there must reach elsewhere."""

    def __init__(self, catalogue: ExpertCatalogue, fit_checker: FitChecker) -> None:
        self._catalogue = catalogue
        self._fit_checker = fit_checker

    def find_missing_types(self, swarm: SwarmState) -> dict[RegionId, list[ExpertTypeId]]:
        """Return region -> types not running there that no host there can run."""
        region_ids = sorted({host.region_id for host in swarm.live_hosts})
        missing: dict[RegionId, list[ExpertTypeId]] = {}
        for region_id in region_ids:
            hosts = [host for host in swarm.live_hosts if host.region_id == region_id]
            for expert in self._catalogue.list_experts():
                if swarm.count_copies(expert.expert_type_id, region_id) > 0:
                    continue
                if any(
                    self._fit_checker.find_largest_fitting_variant(host, expert) is not None
                    for host in hosts
                ):
                    continue
                missing.setdefault(region_id, []).append(expert.expert_type_id)
        return missing

"""Create a placement policy by name, so a scenario or node setting is the only change
needed to try another policy (real nodes, emulation and simulation all use this)."""

import numpy as np

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.placement.coverage_policy import CoveragePolicy
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.gap_filling_policy import GapFillingPolicy
from guthi.domain.placement.placement_policy import PlacementPolicy
from guthi.domain.placement.random_policy import RandomPolicy


def create_placement_policy(
    name: str,
    catalogue: ExpertCatalogue,
    fit_checker: FitChecker,
    generator: np.random.Generator,
    combiners_required: int,
) -> PlacementPolicy:
    """Return the policy called name: gap_filling, random or coverage."""
    if name == "gap_filling":
        return GapFillingPolicy(catalogue, fit_checker, combiners_required)
    if name == "random":
        return RandomPolicy(catalogue, fit_checker, generator)
    if name == "coverage":
        return CoveragePolicy(catalogue, fit_checker, combiners_required)
    raise ValueError(f"unknown placement policy: {name}")

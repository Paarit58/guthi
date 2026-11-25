"""Create a placement policy by name, so a scenario or node setting is the only change
needed to try another policy (real nodes, emulation and simulation all use this)."""

import numpy as np

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.routing_profile import RoutingProfile
from guthi.domain.placement.coverage_policy import CoveragePolicy
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.gap_filling_policy import GapFillingPolicy
from guthi.domain.placement.model_need import compute_model_need
from guthi.domain.placement.placement_policy import PlacementPolicy
from guthi.domain.placement.random_policy import RandomPolicy
from guthi.domain.placement.team_coverage_policy import (
    DEFAULT_COMBINER_CALLS_PER_QUESTION,
    TeamCoveragePolicy,
)

MODEL_AWARE_POLICIES = frozenset({"team_coverage"})  # their repair replaces models, not types


def create_placement_policy(
    name: str,
    catalogue: ExpertCatalogue,
    fit_checker: FitChecker,
    generator: np.random.Generator,
    combiners_required: int,
    routing_profile: RoutingProfile | None = None,
    team_size: int = 2,
    combiner_calls_per_question: float = DEFAULT_COMBINER_CALLS_PER_QUESTION,
) -> PlacementPolicy:
    """Return the policy called name: gap_filling, random, coverage or team_coverage (which
    needs the routing profile and the router's team size)."""
    if name == "gap_filling":
        return GapFillingPolicy(catalogue, fit_checker, combiners_required)
    if name == "random":
        return RandomPolicy(catalogue, fit_checker, generator)
    if name == "coverage":
        return CoveragePolicy(catalogue, fit_checker, combiners_required)
    if name == "team_coverage":
        if routing_profile is None:
            raise ValueError("placement policy team_coverage needs a routing profile")
        return TeamCoveragePolicy(
            catalogue,
            fit_checker,
            compute_model_need(routing_profile, team_size),
            combiners_required,
            combiner_calls_per_question,
        )
    raise ValueError(f"unknown placement policy: {name}")

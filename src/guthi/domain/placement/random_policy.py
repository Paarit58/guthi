"""Baseline placement: a random expert type that fits the joining host."""

import numpy as np

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.placement_policy import SwarmState


class RandomPolicy:
    """Chooses uniformly among the types (experts and combiners) with a fitting variant."""

    name = "random"

    def __init__(
        self, catalogue: ExpertCatalogue, fit_checker: FitChecker, generator: np.random.Generator
    ) -> None:
        self._catalogue = catalogue
        self._fit_checker = fit_checker
        self._generator = generator

    def assign_joining_host(self, host: NodeProfile, swarm: SwarmState) -> Assignment | None:
        """Return a random fitting assignment (largest variant), or None when nothing fits."""
        options: list[Assignment] = []
        for expert_type in self._catalogue.list_expert_types():
            variant = self._fit_checker.find_largest_fitting_variant(host, expert_type)
            if variant is not None:
                options.append(
                    Assignment(
                        node_id=host.node_id,
                        expert_type_id=expert_type.expert_type_id,
                        ollama_model=variant.ollama_model,
                    )
                )
        if not options:
            return None
        return options[int(self._generator.integers(len(options)))]

    def rebalance(self, swarm: SwarmState) -> list[Assignment]:
        """The baseline never reshuffles."""
        return []

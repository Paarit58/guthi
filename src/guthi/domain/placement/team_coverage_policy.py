"""Accuracy-aware placement: host the models the accuracy router needs, in every region."""

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_type import ExpertType, ExpertVariant
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.model_need import ModelNeed
from guthi.domain.placement.placement_policy import SwarmState

DEFAULT_COMBINER_CALLS_PER_QUESTION = 0.26  # disagreeing teams, one-night traces (D74)


class TeamCoveragePolicy:
    """Gap filling by model instead of type (docs/plan-avengers-adoption.md, Phase E).

    1. Combiners until combiners_required: the most accurate combiner model that fits.
    2. Coverage: each needed model (in some cluster's team) once per region, most needed first.
    3. Copies: the fitting model (or combiner) with the highest need per copy in the region;
       a combiner's need is combiner_calls_per_question.
    4. Backups: a host too weak for every needed model gets a backup model (one in no team),
       the least copied in its region first, then the most accurate.
    Each step only considers models that fit the host's memory and time budget.
    """

    name = "team_coverage"

    def __init__(
        self,
        catalogue: ExpertCatalogue,
        fit_checker: FitChecker,
        need: ModelNeed,
        combiners_required: int = 2,
        combiner_calls_per_question: float = DEFAULT_COMBINER_CALLS_PER_QUESTION,
    ) -> None:
        if combiner_calls_per_question < 0:
            raise ValueError("combiner_calls_per_question must not be negative")
        self._catalogue = catalogue
        self._fit_checker = fit_checker
        self._need = need
        self._combiners_required = combiners_required
        self._combiner_calls_per_question = combiner_calls_per_question
        self._expert_of_model: dict[str, tuple[ExpertType, ExpertVariant]] = {}
        for expert_type in catalogue.list_experts():
            for variant in expert_type.variants:
                self._expert_of_model.setdefault(variant.ollama_model, (expert_type, variant))

    def assign_joining_host(self, host: NodeProfile, swarm: SwarmState) -> Assignment | None:
        """Return the joining host's assignment, or None when nothing fits it."""
        combiner_ids = {t.expert_type_id for t in self._catalogue.list_combiners()}
        combiner_count = sum(
            1 for a in swarm.list_live_assignments() if a.expert_type_id in combiner_ids
        )
        combiner = self._choose_combiner(host)
        if combiner is not None and combiner_count < self._combiners_required:
            return combiner

        needed = [m for m in self._need.list_needed_models() if self._fits(host, m)]
        for model in needed:
            if self._count_copies(model, host, swarm) == 0:
                return self._assign_expert(host, model)

        best: Assignment | None = None
        best_need_per_copy = -1.0
        for model in needed:
            need_per_copy = self._need.share_by_model[model] / (
                self._count_copies(model, host, swarm) + 1
            )
            if need_per_copy > best_need_per_copy:  # ties keep the most-needed order
                best, best_need_per_copy = self._assign_expert(host, model), need_per_copy
        if combiner is not None:
            combiner_copies = sum(swarm.count_copies(t, host.region_id) for t in combiner_ids)
            if self._combiner_calls_per_question / (combiner_copies + 1) > best_need_per_copy:
                best = combiner
        if best is not None:
            return best

        backups = [m for m in self._need.backup_models if self._fits(host, m)]
        if not backups:
            return None
        order = {model: index for index, model in enumerate(backups)}  # most accurate first
        model = min(backups, key=lambda m: (self._count_copies(m, host, swarm), order[m]))
        return self._assign_expert(host, model)

    def rebalance(self, swarm: SwarmState) -> list[Assignment]:
        """Never reshuffles; departures are repaired model by model (RepairPlanner)."""
        return []

    def _fits(self, host: NodeProfile, ollama_model: str) -> bool:
        """Whether the model is an expert in the catalogue and runs on the host in time."""
        entry = self._expert_of_model.get(ollama_model)
        return entry is not None and self._fit_checker.can_run(host, *entry)

    def _count_copies(self, ollama_model: str, host: NodeProfile, swarm: SwarmState) -> int:
        expert_type, _ = self._expert_of_model[ollama_model]
        return swarm.count_model_copies(expert_type.expert_type_id, ollama_model, host.region_id)

    def _assign_expert(self, host: NodeProfile, ollama_model: str) -> Assignment:
        expert_type, _ = self._expert_of_model[ollama_model]
        return Assignment(
            node_id=host.node_id,
            expert_type_id=expert_type.expert_type_id,
            ollama_model=ollama_model,
        )

    def _choose_combiner(self, host: NodeProfile) -> Assignment | None:
        """The fitting combiner model with the best calibration accuracy; unprofiled models
        rank last, and among equals the larger one wins (gap filling's rule)."""
        options: list[tuple[float, int, Assignment]] = []
        for combiner in self._catalogue.list_combiners():
            for size_rank, variant in enumerate(combiner.variants):  # smallest first
                if not self._fit_checker.can_run(host, combiner, variant):
                    continue
                accuracy = self._need.find_accuracy(variant.ollama_model)
                options.append(
                    (
                        -1.0 if accuracy is None else accuracy,
                        size_rank,
                        Assignment(
                            node_id=host.node_id,
                            expert_type_id=combiner.expert_type_id,
                            ollama_model=variant.ollama_model,
                        ),
                    )
                )
        if not options:
            return None
        return max(options, key=lambda option: (option[0], option[1]))[2]

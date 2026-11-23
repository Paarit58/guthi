"""Choose which expert types answer a question from their match scores."""

from collections.abc import Mapping
from enum import StrEnum

from guthi.domain.catalogue.expert_catalogue import GENERAL_EXPERT_TYPE_ID
from guthi.domain.models.identifiers import ExpertTypeId

MIN_EXPERT_TYPES = 2  # always at least two views: add general if fewer are chosen


class SelectionRule(StrEnum):
    """How close to the best score a type must be to be kept."""

    RATIO = "ratio"  # score >= selection_ratio x best
    GAP = "gap"  # score >= best - selection_gap


class ExpertSelector:
    """Keeps close matches (at most max_expert_types) and adds general as a second opinion."""

    def __init__(
        self,
        rule: SelectionRule,
        selection_ratio: float,
        selection_gap: float,
        max_expert_types: int = 3,
        min_expert_types: int = MIN_EXPERT_TYPES,
        general_expert_type_id: ExpertTypeId = GENERAL_EXPERT_TYPE_ID,
    ) -> None:
        self._rule = rule
        self._selection_ratio = selection_ratio
        self._selection_gap = selection_gap
        self._max_expert_types = max_expert_types
        self._min_expert_types = min_expert_types  # 1: no second opinion (baseline B2)
        self._general_expert_type_id = general_expert_type_id

    def select_expert_types(self, scores: Mapping[ExpertTypeId, float]) -> list[ExpertTypeId]:
        """Return the chosen types, best score first, with general appended if needed."""
        ranked = sorted(scores, key=lambda expert_type_id: -scores[expert_type_id])
        selected: list[ExpertTypeId] = []
        if ranked:
            best_score = scores[ranked[0]]
            threshold = self._compute_threshold(best_score)
            selected = [t for t in ranked if scores[t] >= threshold][: self._max_expert_types]
        if len(selected) < self._min_expert_types and self._general_expert_type_id not in selected:
            selected.append(self._general_expert_type_id)
        return selected

    def _compute_threshold(self, best_score: float) -> float:
        """The lowest score kept; only the best is kept when the best is not positive."""
        if best_score <= 0:
            return best_score
        if self._rule is SelectionRule.RATIO:
            return self._selection_ratio * best_score
        return best_score - self._selection_gap

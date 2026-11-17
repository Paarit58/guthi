"""Score how well a question matches each expert type by cosine similarity of vectors."""

from collections.abc import Mapping, Sequence

import numpy as np

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.identifiers import ExpertTypeId


class ExpertMatcher:
    """Compares a question vector with every expert vector; the combiner is never matched."""

    def __init__(self, catalogue: ExpertCatalogue) -> None:
        self._expert_type_ids = {t.expert_type_id for t in catalogue.list_experts()}

    def score_expert_types(
        self,
        question_vector: Sequence[float],
        expert_vectors: Mapping[ExpertTypeId, Sequence[float]],
    ) -> dict[ExpertTypeId, float]:
        """Return the cosine similarity of the question to each catalogue expert type."""
        question = np.asarray(question_vector, dtype=float)
        scores: dict[ExpertTypeId, float] = {}
        for expert_type_id, vector in expert_vectors.items():
            if expert_type_id not in self._expert_type_ids:
                continue
            expert = np.asarray(vector, dtype=float)
            if expert.shape != question.shape:
                raise ValueError(
                    f"vector of {expert_type_id} has length {expert.size}, "
                    f"question vector has {question.size}"
                )
            scores[expert_type_id] = _compute_cosine_similarity(question, expert)
        return scores


def _compute_cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Cosine similarity, or 0 when either vector is all zero."""
    norm_product = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norm_product == 0.0:
        return 0.0
    return float(np.dot(first, second)) / norm_product

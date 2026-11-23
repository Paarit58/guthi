"""Rank models for a question by their measured accuracy on its nearest topic cluster
(Avengers-style routing; decisions D69)."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np

from guthi.domain.models.routing_profile import RoutingProfile


@dataclass(frozen=True)
class RankedModel:
    """A model and its expected accuracy for one question."""

    ollama_model: str
    accuracy: float


class AccuracyRouter:
    """Nearest cluster by cosine similarity, then models by that cluster's accuracy.

    A question less similar than the profile's threshold to every centre is unfamiliar:
    models are then ranked by their overall accuracy.
    """

    def __init__(self, profile: RoutingProfile) -> None:
        self._profile = profile.check_consistency()
        centroids = np.asarray([c.centroid for c in profile.clusters], dtype=float)
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        self._centroids = centroids / np.where(norms == 0, 1.0, norms)

    def find_cluster(self, question_vector: Sequence[float]) -> tuple[int | None, float]:
        """The nearest cluster's index (None if unfamiliar) and its cosine similarity."""
        vector = np.asarray(question_vector, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return None, 0.0
        similarities = self._centroids @ (vector / norm)
        index = int(np.argmax(similarities))
        similarity = float(similarities[index])
        if similarity < self._profile.unfamiliar_below_similarity:
            return None, similarity
        return index, similarity

    def rank_models(
        self,
        question_vector: Sequence[float],
        available_models: Collection[str] | None = None,
    ) -> list[RankedModel]:
        """Models best first (ties: profile order); only available ones if given."""
        index, _ = self.find_cluster(question_vector)
        return self.rank_models_for_cluster(index, available_models)

    def rank_models_for_cluster(
        self, cluster_index: int | None, available_models: Collection[str] | None = None
    ) -> list[RankedModel]:
        """Models best first for a known cluster (None: unfamiliar, overall accuracy)."""
        accuracy = (
            self._profile.overall_accuracy_by_model
            if cluster_index is None
            else self._profile.clusters[cluster_index].accuracy_by_model
        )
        order = {model: position for position, model in enumerate(self._profile.models)}
        candidates = [
            m for m in self._profile.models if available_models is None or m in available_models
        ]
        ranked = sorted(candidates, key=lambda m: (-accuracy.get(m, 0.0), order[m]))
        return [RankedModel(ollama_model=m, accuracy=accuracy.get(m, 0.0)) for m in ranked]

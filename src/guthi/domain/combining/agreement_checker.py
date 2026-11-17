"""Decide whether expert answers agree, so the combiner can be skipped."""

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from guthi.domain.combining.answer_extractor import AnswerExtractor, ExtractedValue


class AgreementChecker:
    """Two answers agree if their extracted values are equal or, when either has no value,
    if their embedding similarity is above the threshold. Every pair must agree."""

    def __init__(self, extractor: AnswerExtractor, similarity_threshold: float) -> None:
        self._extractor = extractor
        self._similarity_threshold = similarity_threshold

    def should_compare_embeddings(self, texts: Sequence[str]) -> bool:
        """Return whether some answer has no extractable value, so vectors are needed."""
        return any(self._extractor.extract_value(text) is None for text in texts)

    def are_in_agreement(
        self, texts: Sequence[str], vectors: Sequence[Sequence[float]] | None = None
    ) -> bool:
        """Return whether all answers agree; vectors are aligned with texts."""
        values = [self._extractor.extract_value(text) for text in texts]
        if vectors is None and any(value is None for value in values) and len(texts) > 1:
            raise ValueError("answers without a final value need embedding vectors")
        for first, second in combinations(range(len(texts)), 2):
            if not self._is_pair_in_agreement(values, vectors, first, second):
                return False
        return True

    def _is_pair_in_agreement(
        self,
        values: Sequence[ExtractedValue | None],
        vectors: Sequence[Sequence[float]] | None,
        first: int,
        second: int,
    ) -> bool:
        """Compare one pair by value, or by embedding similarity if either has no value."""
        first_value, second_value = values[first], values[second]
        if first_value is not None and second_value is not None:
            return first_value == second_value
        assert vectors is not None
        return _compute_cosine_similarity(vectors[first], vectors[second]) > (
            self._similarity_threshold
        )


def _compute_cosine_similarity(first: Sequence[float], second: Sequence[float]) -> float:
    """Cosine similarity, or 0 when either vector is all zero."""
    first_array = np.asarray(first, dtype=float)
    second_array = np.asarray(second, dtype=float)
    norm_product = float(np.linalg.norm(first_array) * np.linalg.norm(second_array))
    if norm_product == 0.0:
        return 0.0
    return float(np.dot(first_array, second_array)) / norm_product

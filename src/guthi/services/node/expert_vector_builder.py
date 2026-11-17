"""Turn each expert type's example questions into one averaged expert vector."""

from collections.abc import Mapping

import numpy as np

from guthi.domain.models.identifiers import ExpertTypeId
from guthi.ports.embedder import Embedder


async def build_expert_vectors(
    embedder: Embedder, examples_by_type: Mapping[ExpertTypeId, list[str]]
) -> dict[ExpertTypeId, list[float]]:
    """Return the mean example vector of every type that has examples."""
    vectors: dict[ExpertTypeId, list[float]] = {}
    for expert_type_id, examples in examples_by_type.items():
        if not examples:
            continue
        embedded = np.asarray(await embedder.embed(examples), dtype=float)
        vectors[expert_type_id] = [float(value) for value in embedded.mean(axis=0)]
    return vectors

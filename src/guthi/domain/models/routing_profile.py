"""The routing profile: topic clusters of calibration questions and each model's measured
accuracy in each cluster (Avengers-style routing, decisions D69)."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field


class ClusterProfile(BaseModel):
    """One topic cluster: its centre and every model's accuracy on its questions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    centroid: list[float] = Field(min_length=1)
    question_count: int = Field(ge=0)
    # Smoothed toward each model's overall accuracy when the cluster has few questions.
    accuracy_by_model: dict[str, float]


class RoutingProfile(BaseModel):
    """Built once from the calibration traces; shipped like the catalogue."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    embedder_model: str = Field(min_length=1)  # questions must be embedded with the same model
    models: list[str] = Field(min_length=1)  # Ollama model names
    overall_accuracy_by_model: dict[str, float]
    clusters: list[ClusterProfile] = Field(min_length=1)
    # A question less similar than this to every centre is "unfamiliar": overall accuracy is used.
    unfamiliar_below_similarity: float = Field(ge=-1, le=1)

    def check_consistency(self) -> Self:
        """Every centre must have the same length; raise ValueError otherwise."""
        lengths = {len(cluster.centroid) for cluster in self.clusters}
        if len(lengths) != 1:
            raise ValueError(f"cluster centres have different lengths: {sorted(lengths)}")
        return self

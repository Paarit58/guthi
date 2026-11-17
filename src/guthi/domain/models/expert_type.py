"""One expert type of the catalogue: what it is good at and which models can run it."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from guthi.domain.models.identifiers import ExpertTypeId


class ExpertRole(StrEnum):
    """Whether a type answers questions or combines other answers."""

    EXPERT = "expert"
    COMBINER = "combiner"


class ExpertVariant(BaseModel):
    """One model size that can run an expert type."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ollama_model: str = Field(min_length=1)  # "qwen2-math:1.5b"
    memory_gb: float = Field(gt=0)


class ExpertType(BaseModel):
    """One entry of catalogue/experts.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expert_type_id: ExpertTypeId = Field(min_length=1)  # "math"
    description: str = Field(min_length=1)
    role: ExpertRole
    variants: list[ExpertVariant] = Field(min_length=1)  # smallest first
    examples_file: str | None = None  # relative to the catalogue; combiners have none
    avg_answer_tokens: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_variants_and_examples(self) -> Self:
        """Variants must be ordered smallest first; experts need example questions."""
        sizes_gb = [variant.memory_gb for variant in self.variants]
        if sizes_gb != sorted(sizes_gb):
            raise ValueError(f"variants of {self.expert_type_id} must be ordered smallest first")
        if self.role is ExpertRole.EXPERT and not self.examples_file:
            raise ValueError(f"expert type {self.expert_type_id} needs an examples_file")
        return self

"""Tests for ExpertType and ExpertVariant."""

import pytest
from pydantic import ValidationError

from guthi.domain.models.expert_type import ExpertRole, ExpertType, ExpertVariant
from guthi.domain.models.identifiers import ExpertTypeId

from tests.factories import make_expert_type


def test_rejects_negative_memory_when_creating_variant() -> None:
    with pytest.raises(ValidationError):
        ExpertVariant(ollama_model="qwen3:4b", memory_gb=-2.5)


def test_rejects_empty_expert_type_id() -> None:
    with pytest.raises(ValidationError):
        make_expert_type("", [1.0])


def test_rejects_type_without_variants() -> None:
    with pytest.raises(ValidationError):
        make_expert_type("math", [])


def test_rejects_variants_not_ordered_smallest_first() -> None:
    with pytest.raises(ValidationError):
        make_expert_type("code", [2.0, 1.1])


def test_rejects_expert_without_examples_file() -> None:
    with pytest.raises(ValidationError):
        ExpertType(
            expert_type_id=ExpertTypeId("math"),
            description="Arithmetic",
            role=ExpertRole.EXPERT,
            variants=[ExpertVariant(ollama_model="qwen2-math:1.5b", memory_gb=1.0)],
            examples_file=None,
            avg_answer_tokens=250,
        )


def test_allows_combiner_without_examples_file() -> None:
    combiner = make_expert_type("combiner", [2.5, 4.7], role=ExpertRole.COMBINER)

    assert combiner.examples_file is None
    assert combiner.variants[-1].memory_gb == 4.7

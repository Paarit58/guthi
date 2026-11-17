"""Tests for ExpertCatalogue."""

import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_type import ExpertRole
from guthi.domain.models.identifiers import ExpertTypeId

from tests.factories import make_expert_type


@pytest.fixture
def catalogue() -> ExpertCatalogue:
    return ExpertCatalogue(
        [
            make_expert_type("general", [1.4, 2.5]),
            make_expert_type("math", [1.0]),
            make_expert_type("medical", [3.3]),
            make_expert_type("combiner", [2.5, 4.7], role=ExpertRole.COMBINER),
        ]
    )


def test_finds_type_by_id(catalogue: ExpertCatalogue) -> None:
    assert catalogue.get_expert_type(ExpertTypeId("math")).variants[0].memory_gb == 1.0


def test_raises_key_error_when_type_unknown(catalogue: ExpertCatalogue) -> None:
    with pytest.raises(KeyError):
        catalogue.get_expert_type(ExpertTypeId("law"))


def test_reports_whether_type_exists(catalogue: ExpertCatalogue) -> None:
    assert catalogue.has_expert_type(ExpertTypeId("medical"))
    assert not catalogue.has_expert_type(ExpertTypeId("law"))


def test_lists_experts_in_catalogue_order_without_combiners(catalogue: ExpertCatalogue) -> None:
    assert [t.expert_type_id for t in catalogue.list_experts()] == ["general", "math", "medical"]


def test_lists_combiners(catalogue: ExpertCatalogue) -> None:
    assert [t.expert_type_id for t in catalogue.list_combiners()] == ["combiner"]


def test_lists_all_types_in_catalogue_order(catalogue: ExpertCatalogue) -> None:
    assert [t.expert_type_id for t in catalogue.list_expert_types()] == [
        "general",
        "math",
        "medical",
        "combiner",
    ]


def test_computes_smallest_memory_over_all_variants(catalogue: ExpertCatalogue) -> None:
    assert catalogue.compute_smallest_memory_gb() == 1.0


def test_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ExpertCatalogue([make_expert_type("math", [1.0]), make_expert_type("math", [2.0])])


def test_rejects_empty_catalogue() -> None:
    with pytest.raises(ValueError, match="empty"):
        ExpertCatalogue([])

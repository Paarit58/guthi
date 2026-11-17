"""Tests for ExpertMatcher."""

import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.identifiers import ExpertTypeId
from guthi.domain.routing.expert_matcher import ExpertMatcher

from tests.factories import make_mvp_catalogue_types


@pytest.fixture
def matcher() -> ExpertMatcher:
    return ExpertMatcher(ExpertCatalogue(make_mvp_catalogue_types()))


def test_scores_cosine_similarity_per_expert_type(matcher: ExpertMatcher) -> None:
    scores = matcher.score_expert_types(
        [1.0, 0.0],
        {ExpertTypeId("math"): [2.0, 0.0], ExpertTypeId("general"): [1.0, 1.0]},
    )

    assert scores[ExpertTypeId("math")] == pytest.approx(1.0)
    assert scores[ExpertTypeId("general")] == pytest.approx(0.7071, abs=1e-4)


def test_never_scores_the_combiner(matcher: ExpertMatcher) -> None:
    scores = matcher.score_expert_types(
        [1.0, 0.0],
        {ExpertTypeId("combiner"): [1.0, 0.0], ExpertTypeId("math"): [0.0, 1.0]},
    )

    assert ExpertTypeId("combiner") not in scores


def test_ignores_types_not_in_catalogue(matcher: ExpertMatcher) -> None:
    scores = matcher.score_expert_types([1.0, 0.0], {ExpertTypeId("law"): [1.0, 0.0]})

    assert scores == {}


def test_scores_zero_when_a_vector_is_all_zero(matcher: ExpertMatcher) -> None:
    scores = matcher.score_expert_types([0.0, 0.0], {ExpertTypeId("math"): [1.0, 0.0]})

    assert scores[ExpertTypeId("math")] == 0.0


def test_rejects_vectors_of_different_length(matcher: ExpertMatcher) -> None:
    with pytest.raises(ValueError):
        matcher.score_expert_types([1.0, 0.0], {ExpertTypeId("math"): [1.0, 0.0, 0.0]})

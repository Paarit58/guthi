"""Tests for ExpertSelector."""

from guthi.domain.models.identifiers import ExpertTypeId
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule


def scores_of(**values: float) -> dict[ExpertTypeId, float]:
    return {ExpertTypeId(name): score for name, score in values.items()}


def test_selects_two_specialists_for_mixed_question() -> None:
    selector = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)

    selected = selector.select_expert_types(
        scores_of(medical=0.81, code=0.20, math=0.78, general=0.45)
    )

    assert selected == ["medical", "math"]


def test_adds_general_when_only_one_type_matches() -> None:
    selector = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)

    selected = selector.select_expert_types(scores_of(math=0.82, general=0.45, code=0.20))

    assert selected == ["math", "general"]


def test_adds_general_even_when_it_has_no_score() -> None:
    selector = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)

    assert selector.select_expert_types(scores_of(math=0.9)) == ["math", "general"]


def test_does_not_add_general_twice_when_general_is_the_only_match() -> None:
    selector = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)

    assert selector.select_expert_types(scores_of(general=0.9, math=0.1)) == ["general"]


def test_ratio_and_gap_rules_differ_on_close_scores() -> None:
    scores = scores_of(general=0.50, math=0.47, code=0.43, medical=0.41)
    ratio = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)
    gap = ExpertSelector(SelectionRule.GAP, selection_ratio=0.8, selection_gap=0.05)

    assert ratio.select_expert_types(scores) == ["general", "math", "code"]
    assert gap.select_expert_types(scores) == ["general", "math"]


def test_keeps_at_most_the_maximum_number_of_types() -> None:
    selector = ExpertSelector(
        SelectionRule.RATIO, selection_ratio=0.5, selection_gap=0.05, max_expert_types=2
    )

    selected = selector.select_expert_types(scores_of(a=0.9, b=0.85, c=0.8, general=0.1))

    assert selected == ["a", "b"]


def test_keeps_only_the_best_when_best_score_is_not_positive() -> None:
    selector = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)

    assert selector.select_expert_types(scores_of(math=-0.1, code=-0.2)) == ["math", "general"]


def test_selects_nothing_from_no_scores() -> None:
    selector = ExpertSelector(SelectionRule.GAP, selection_ratio=0.8, selection_gap=0.05)

    assert selector.select_expert_types({}) == ["general"]


def test_routes_to_one_expert_when_minimum_is_one() -> None:
    selector = ExpertSelector(
        SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05, min_expert_types=1
    )

    assert selector.select_expert_types(scores_of(math=0.82, general=0.45)) == ["math"]

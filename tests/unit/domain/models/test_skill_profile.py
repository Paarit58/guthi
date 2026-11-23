"""Tests for SkillProfile and its accuracy, overlap and coverage helpers."""

import pytest
from pydantic import ValidationError

from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.domain.models.skill_profile import SkillProfile, compute_coverage, compute_overlap

QUESTIONS = [QuestionId(f"q{i}") for i in range(10)]


def profile(name: str, results: list[bool]) -> SkillProfile:
    return SkillProfile.from_results(ExpertTypeId(name), QUESTIONS, results)


MATH = profile("math", [True] * 6 + [False] * 4)
GENERAL = profile("general", [False] * 4 + [True] * 6)


def test_packs_one_bit_per_question() -> None:
    assert len(MATH.correct_bits) == 2
    assert MATH.list_results() == [True] * 6 + [False] * 4
    assert MATH.compute_accuracy() == pytest.approx(0.6)


def test_overlap_is_the_share_both_get_wrong() -> None:
    assert compute_overlap(MATH, GENERAL) == pytest.approx(0.0)
    assert compute_overlap(MATH, MATH) == pytest.approx(0.4)


def test_coverage_is_the_share_at_least_one_gets_right() -> None:
    assert compute_coverage([MATH]) == pytest.approx(0.6)
    assert compute_coverage([MATH, GENERAL]) == pytest.approx(1.0)
    assert compute_coverage([]) == 0.0


def test_round_trips_through_json() -> None:
    assert SkillProfile.model_validate_json(MATH.model_dump_json()) == MATH


def test_rejects_profiles_over_different_questions() -> None:
    other = SkillProfile.from_results(ExpertTypeId("code"), QUESTIONS[:5], [True] * 5)

    with pytest.raises(ValueError):
        compute_overlap(MATH, other)


def test_rejects_wrong_bit_count() -> None:
    with pytest.raises(ValidationError):
        SkillProfile(expert_type_id=ExpertTypeId("x"), question_ids=QUESTIONS, correct_bits=b"\x00")

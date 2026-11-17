"""Tests for CombineDecider: timeout, direct, agreed, combined and fallback."""

from guthi.domain.combining.combine_decision import (
    NO_ANSWER_TEXT,
    CombineDecider,
)
from guthi.domain.models.answer import AnswerMethod
from guthi.domain.models.identifiers import ExpertTypeId

from tests.factories import make_answer

SCORES = {ExpertTypeId("math"): 0.82, ExpertTypeId("general"): 0.45}
decider = CombineDecider()


def test_times_out_without_answers() -> None:
    decision = decider.decide([], SCORES, is_agreed=False)

    assert decision.method is AnswerMethod.TIMEOUT
    assert decision.chosen_answer is None
    assert decision.text == NO_ANSWER_TEXT
    assert not decision.should_call_combiner


def test_returns_a_single_answer_directly() -> None:
    answer = make_answer("e", "general", "Rs 180")

    decision = decider.decide([answer], SCORES, is_agreed=False)

    assert decision.method is AnswerMethod.DIRECT
    assert decision.chosen_answer == answer


def test_agreement_skips_the_combiner() -> None:
    answers = [make_answer("e", "general", "Answer: 162"), make_answer("g", "math", "Answer: 162")]

    decision = decider.decide(answers, SCORES, is_agreed=True)

    assert decision.method is AnswerMethod.AGREED
    assert not decision.should_call_combiner
    assert decision.chosen_answer == answers[1]  # math matched best


def test_calls_combiner_when_answers_disagree() -> None:
    answers = [make_answer("e", "general", "Answer: 180"), make_answer("g", "math", "Answer: 162")]

    decision = decider.decide(answers, SCORES, is_agreed=False)

    assert decision.method is AnswerMethod.COMBINED
    assert decision.should_call_combiner
    assert decision.chosen_answer == answers[1]  # kept as the fallback


def test_falls_back_to_best_matching_expert_when_combiner_fails() -> None:
    answers = [make_answer("e", "general", "Answer: 180"), make_answer("g", "math", "Answer: 162")]
    decision = decider.decide(answers, SCORES, is_agreed=False)

    fallback = decider.decide_after_combiner_failure(decision)

    assert fallback.method is AnswerMethod.FALLBACK
    assert fallback.text == "Answer: 162"
    assert not fallback.should_call_combiner

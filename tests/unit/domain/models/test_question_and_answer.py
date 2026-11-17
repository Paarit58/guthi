"""Tests for Question, ExpertAnswer and FinalAnswer."""

import pytest
from pydantic import ValidationError

from guthi.domain.models.answer import AnswerMethod, ExpertAnswer, FinalAnswer
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, QuestionId, RegionId
from guthi.domain.models.question import Question


def test_question_has_20_second_deadline_by_default() -> None:
    question = Question(
        question_id=QuestionId("q1"), text="What is 2 + 2?", origin_region_id=RegionId("ktm")
    )

    assert question.deadline_s == 20.0


def test_question_rejects_empty_text() -> None:
    with pytest.raises(ValidationError):
        Question(question_id=QuestionId("q1"), text="", origin_region_id=RegionId("ktm"))


def test_question_rejects_non_positive_deadline() -> None:
    with pytest.raises(ValidationError):
        Question(
            question_id=QuestionId("q1"),
            text="Hi",
            deadline_s=0,
            origin_region_id=RegionId("ktm"),
        )


def test_expert_answer_rejects_negative_latency() -> None:
    with pytest.raises(ValidationError):
        ExpertAnswer(
            question_id=QuestionId("q1"),
            node_id=NodeId("node-a"),
            expert_type_id=ExpertTypeId("math"),
            text="Answer: 4",
            output_tokens=3,
            latency_s=-0.1,
        )


def test_final_answer_reads_method_from_its_value() -> None:
    final = FinalAnswer.model_validate(
        {
            "question_id": "q1",
            "text": "Rs 162",
            "method": "combined",
            "experts_asked": ["math", "general"],
            "experts_answered": ["math", "general"],
            "latency_s": 9.8,
        }
    )

    assert final.method is AnswerMethod.COMBINED

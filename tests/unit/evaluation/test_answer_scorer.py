"""Tests for AnswerScorer with tricky answer formats."""

import pytest

from guthi.domain.combining.answer_extractor import AnswerKind
from guthi.evaluation.answer_scorer import AnswerScorer

scorer = AnswerScorer()


@pytest.mark.parametrize(
    ("text", "correct", "expected"),
    [
        ("12 x 15 = 180; 10% off is 18, so 162.\nAnswer: 162", "162", True),
        ("The total is Rs 1,620.", "1620", True),
        ("#### 72", "72", True),
        ("So the answer is 3.50 dollars.", "3.5", True),
        ("Answer: $18.00", "18", True),
        ("Answer: -4", "-4", True),
        ("First 10, then 20, finally 25.", "25", True),
        ("Answer: 162 (I first thought 180)", "162", True),
        ("Answer: 180", "162", False),
        ("I cannot solve this.", "162", False),
    ],
)
def test_scores_numbers(text: str, correct: str, expected: bool) -> None:
    assert scorer.is_correct(text, AnswerKind.NUMBER, correct) is expected


@pytest.mark.parametrize(
    ("text", "correct", "expected"),
    [
        ("Answer: B", "B", True),
        ("Answer: (c)", "C", True),
        ("answer: d. Because the liver ...", "D", True),
        ("Option A is wrong; the correct choice is C.", "C", True),
        ("The answer is B", "B", True),
        ("Answer: A", "B", False),
        ("None of these look right.", "A", False),
    ],
)
def test_scores_options(text: str, correct: str, expected: bool) -> None:
    assert scorer.is_correct(text, AnswerKind.OPTION, correct) is expected


def test_a_bad_correct_answer_never_matches() -> None:
    assert not scorer.is_correct("Answer: 4", AnswerKind.NUMBER, "four")


@pytest.mark.parametrize(
    ("text", "correct", "expected"),
    [
        ("Answer: Yes", "Yes", True),
        ("Answer: (C)", "(C)", True),
        ("Answer: c", "(C)", True),
        ("Answer: valid", "invalid", False),
        ("Answer: False", "True", False),
    ],
)
def test_scores_labels(text: str, correct: str, expected: bool) -> None:
    assert scorer.is_correct(text, AnswerKind.LABEL, correct) is expected

"""Tests for AgreementChecker."""

import pytest

from guthi.domain.combining.agreement_checker import AgreementChecker
from guthi.domain.combining.answer_extractor import AnswerExtractor


@pytest.fixture
def checker() -> AgreementChecker:
    return AgreementChecker(AnswerExtractor(), similarity_threshold=0.9)


def test_agrees_when_extracted_values_are_equal(checker: AgreementChecker) -> None:
    texts = ["12 x 13.5 = 162\nAnswer: 162", "Total: Answer: Rs 162.00"]

    assert not checker.should_compare_embeddings(texts)
    assert checker.are_in_agreement(texts)


def test_disagrees_when_values_differ(checker: AgreementChecker) -> None:
    assert not checker.are_in_agreement(["Answer: 162", "Answer: 180"])


def test_compares_embeddings_when_answers_have_no_value(checker: AgreementChecker) -> None:
    texts = ["Rest and drink fluids.", "Drink fluids and rest."]

    assert checker.should_compare_embeddings(texts)
    assert checker.are_in_agreement(texts, [[1.0, 0.0], [0.99, 0.05]])
    assert not checker.are_in_agreement(texts, [[1.0, 0.0], [0.5, 0.5]])


def test_requires_every_pair_to_agree(checker: AgreementChecker) -> None:
    texts = ["a", "b", "c"]
    vectors = [[1.0, 0.0], [0.99, 0.05], [0.0, 1.0]]

    assert not checker.are_in_agreement(texts, vectors)


def test_needs_embeddings_when_one_answer_has_no_value(checker: AgreementChecker) -> None:
    with pytest.raises(ValueError):
        checker.are_in_agreement(["Answer: 4", "It is four."])


def test_single_answer_agrees_with_itself(checker: AgreementChecker) -> None:
    assert checker.are_in_agreement(["anything"])

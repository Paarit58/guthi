"""Tests for AnswerExtractor."""

from decimal import Decimal

import pytest

from guthi.domain.combining.answer_extractor import AnswerExtractor, AnswerKind, ExtractedValue

extractor = AnswerExtractor()


def number(value: str) -> ExtractedValue:
    return ExtractedValue(kind=AnswerKind.NUMBER, number=Decimal(value))


def option(letter: str) -> ExtractedValue:
    return ExtractedValue(kind=AnswerKind.OPTION, option=letter)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Each pen costs 13.5, so the total is 162.\nAnswer: Rs 162", number("162")),
        ("Answer: 1,620.50", number("1620.5")),
        ("so the result is\n#### 42", number("42")),
        ("The answer is -7.", number("-7")),
        ("Answer: $3.00", number("3")),
        ("Answer: B", option("B")),
        ("Answer: (c) because ...", option("C")),
        ("Answer: 12. Earlier I said Answer: 10", number("10")),
    ],
)
def test_extracts_value_after_a_marker(text: str, expected: ExtractedValue) -> None:
    assert extractor.extract_value(text) == expected


def test_finds_no_value_in_free_text_without_marker() -> None:
    assert extractor.extract_value("Drink 2 litres of water and rest for 3 days.") is None


def test_finds_no_value_when_marker_has_nothing_usable() -> None:
    assert extractor.extract_value("Answer: it depends on the context.") is None


def test_uses_last_number_when_number_expected() -> None:
    text = "Price is 15, 12 pens with 10% off gives 162 in total."

    assert extractor.extract_value(text, AnswerKind.NUMBER) == number("162")


def test_uses_last_standalone_letter_when_option_expected() -> None:
    text = "Option A is wrong, so the best choice is D."

    assert extractor.extract_value(text, AnswerKind.OPTION) == option("D")


def test_reads_marker_as_option_when_option_expected() -> None:
    assert extractor.extract_value("Answer: d", AnswerKind.OPTION) == option("D")


def test_finds_nothing_when_expected_kind_is_absent() -> None:
    assert extractor.extract_value("no digits here", AnswerKind.NUMBER) is None
    assert extractor.extract_value("no options here", AnswerKind.OPTION) is None


def test_compares_numbers_as_decimals() -> None:
    assert extractor.extract_value("Answer: 162.00") == extractor.extract_value("Answer: 162")


def label(value: str) -> ExtractedValue:
    return ExtractedValue(kind=AnswerKind.LABEL, label=value)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The statement holds.\nAnswer: Yes", label("yes")),
        ("Answer: **True**", label("true")),
        ("Answer: invalid, because the premise fails", label("invalid")),
        ("Answer: (F)", label("f")),
        ("Answer: (k) the shape", label("k")),
        ("so the answer is No.", label("no")),
    ],
)
def test_reads_a_short_label_when_label_expected(text: str, expected: ExtractedValue) -> None:
    assert extractor.extract_value(text, AnswerKind.LABEL) == expected


def test_finds_no_label_without_a_marker() -> None:
    assert extractor.extract_value("I think it is probably yes", AnswerKind.LABEL) is None


def test_normalises_a_reference_label_the_same_way() -> None:
    from guthi.domain.combining.answer_extractor import normalise_label

    assert normalise_label("(B)") == "b"
    assert normalise_label("Valid") == "valid"
    assert normalise_label(" True. ") == "true"

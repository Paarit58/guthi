"""Extract the final number, option or label from an answer text.

Without a known answer kind (agreement between experts) only explicit markers count:
"Answer:", "####" or "answer is". With a known kind (benchmark scoring) the last number,
or the last standalone A to D, is used when no marker gives a value. A label (a short exact
answer such as "yes", "valid" or "(F)") is only read after a marker.
"""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum


class AnswerKind(StrEnum):
    """The kind of short answer a question expects."""

    NUMBER = "number"
    OPTION = "option"  # a letter A to D
    LABEL = "label"  # a short exact answer: yes/no, true/false, valid/invalid, (A) to (R)


@dataclass(frozen=True)
class ExtractedValue:
    """A final value: a decimal number, an option letter A to D, or a normalised label."""

    kind: AnswerKind
    number: Decimal | None = None
    option: str | None = None
    label: str | None = None


_MARKER_PATTERN = re.compile(r"answer\s*:|####|answer is", re.IGNORECASE)
_NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# An option right after a marker: "B", "B.", "B)", "(b)".
_LEADING_OPTION_PATTERN = re.compile(r"^\s*(?:\(([A-Da-d])\)|([A-D])(?![\w]))")
_LEADING_OPTION_ANY_CASE_PATTERN = re.compile(r"^\s*\(?([A-Da-d])(?![\w])")
_STANDALONE_OPTION_PATTERN = re.compile(r"\b([A-D])\b")
_CURRENCY_PATTERN = re.compile(r"(?:rs\.?|npr|inr|usd|eur|[$€£₹])", re.IGNORECASE)
# A label: a letter in parentheses, "(F)", or the first word, without markdown or punctuation.
_LABEL_LETTER_PATTERN = re.compile(r"^\(([a-z])\)")
_LABEL_WORD_PATTERN = re.compile(r"^[a-z0-9]+")


def normalise_label(text: str) -> str:
    """The comparable form of a label: "(B)" -> "b", " True. " -> "true", "**Yes**" -> "yes"."""
    cleaned = text.strip().strip("*_`'\"").strip().lower()
    letter = _LABEL_LETTER_PATTERN.match(cleaned)
    if letter is not None:
        return letter.group(1)
    word = _LABEL_WORD_PATTERN.match(cleaned)
    return word.group(0) if word is not None else ""


class AnswerExtractor:
    """Finds the value an answer commits to, shared by agreement and benchmark scoring."""

    def extract_value(
        self, text: str, expected_kind: AnswerKind | None = None
    ) -> ExtractedValue | None:
        """Return the final value of the text, or None for free text."""
        after_marker = _find_text_after_last_marker(text)
        if expected_kind is AnswerKind.LABEL:
            if after_marker is None or not after_marker.strip():
                return None
            label = normalise_label(after_marker.strip().splitlines()[0])
            return ExtractedValue(kind=AnswerKind.LABEL, label=label) if label else None
        if after_marker is not None:
            value = _read_value_after_marker(after_marker, expected_kind)
            if value is not None:
                return value
        if expected_kind is AnswerKind.NUMBER:
            return _read_last_number(text)
        if expected_kind is AnswerKind.OPTION:
            matches = _STANDALONE_OPTION_PATTERN.findall(text)
            return ExtractedValue(kind=AnswerKind.OPTION, option=matches[-1]) if matches else None
        return None


def _find_text_after_last_marker(text: str) -> str | None:
    """The text after the last answer marker, or None if there is no marker."""
    markers = list(_MARKER_PATTERN.finditer(text))
    return text[markers[-1].end() :] if markers else None


def _read_value_after_marker(text: str, expected_kind: AnswerKind | None) -> ExtractedValue | None:
    """Read an option or a number at the start of the text after a marker."""
    if expected_kind is not AnswerKind.NUMBER:
        pattern = (
            _LEADING_OPTION_ANY_CASE_PATTERN
            if expected_kind is AnswerKind.OPTION
            else _LEADING_OPTION_PATTERN
        )
        match = pattern.match(text)
        if match is not None:
            letter = next(group for group in match.groups() if group)
            return ExtractedValue(kind=AnswerKind.OPTION, option=letter.upper())
        if expected_kind is AnswerKind.OPTION:
            return None
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    return _read_first_number(first_line)


def _read_first_number(text: str) -> ExtractedValue | None:
    """The first number in the text, with currency and thousands separators removed."""
    numbers = _NUMBER_PATTERN.findall(_CURRENCY_PATTERN.sub(" ", text))
    return _to_number_value(numbers[0]) if numbers else None


def _read_last_number(text: str) -> ExtractedValue | None:
    """The last number in the text, with currency and thousands separators removed."""
    numbers = _NUMBER_PATTERN.findall(_CURRENCY_PATTERN.sub(" ", text))
    return _to_number_value(numbers[-1]) if numbers else None


def _to_number_value(raw: str) -> ExtractedValue | None:
    """Parse a number like "1,620.50" as a decimal."""
    try:
        return ExtractedValue(kind=AnswerKind.NUMBER, number=Decimal(raw.replace(",", "")))
    except InvalidOperation:
        return None

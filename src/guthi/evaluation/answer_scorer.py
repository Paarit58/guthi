"""Score a final answer against the correct one, with the shared answer extractor."""

from decimal import Decimal, InvalidOperation

from guthi.domain.combining.answer_extractor import AnswerExtractor, AnswerKind, normalise_label


class AnswerScorer:
    """Number: the value after a marker, else the last number, compared as a decimal.
    Option: the letter after 'Answer:', else the last standalone A to D.
    Label: the first word (or parenthesised letter) after 'Answer:', normalised."""

    def __init__(self, extractor: AnswerExtractor | None = None) -> None:
        self._extractor = extractor or AnswerExtractor()

    def is_correct(self, text: str, answer_kind: AnswerKind, correct_answer: str) -> bool:
        """Return whether the text's final value equals the correct answer."""
        value = self._extractor.extract_value(text, answer_kind)
        if value is None:
            return False
        if answer_kind is AnswerKind.OPTION:
            return value.option == correct_answer.strip().upper()
        if answer_kind is AnswerKind.LABEL:
            return value.label == normalise_label(correct_answer)
        try:
            return value.number == Decimal(correct_answer.replace(",", "").strip())
        except InvalidOperation:
            return False

"""Decide how the final answer is made: timeout, direct, agreed, combined or fallback."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from guthi.domain.models.answer import AnswerMethod, ExpertAnswer
from guthi.domain.models.identifiers import ExpertTypeId

NO_ANSWER_TEXT = "No answer in time"
NO_EXPERT_TEXT = "No expert available right now"


@dataclass(frozen=True)
class CombineDecision:
    """The method and the answer to return.

    For COMBINED, chosen_answer is the fallback used if the combiner fails or is too slow.
    """

    method: AnswerMethod
    chosen_answer: ExpertAnswer | None

    @property
    def should_call_combiner(self) -> bool:
        """Whether the combiner must write the final answer."""
        return self.method is AnswerMethod.COMBINED

    @property
    def text(self) -> str:
        """The text to return when the combiner is not called."""
        return self.chosen_answer.text if self.chosen_answer is not None else NO_ANSWER_TEXT


class CombineDecider:
    """Applies the client's combining rules in order."""

    def decide(
        self,
        answers: Sequence[ExpertAnswer],
        scores: Mapping[ExpertTypeId, float],
        is_agreed: bool,
    ) -> CombineDecision:
        """Return the decision for the answers collected within the expert time."""
        if not answers:
            return CombineDecision(method=AnswerMethod.TIMEOUT, chosen_answer=None)
        if len(answers) == 1:
            return CombineDecision(method=AnswerMethod.DIRECT, chosen_answer=answers[0])
        best_matching = max(answers, key=lambda a: scores.get(a.expert_type_id, float("-inf")))
        method = AnswerMethod.AGREED if is_agreed else AnswerMethod.COMBINED
        return CombineDecision(method=method, chosen_answer=best_matching)

    def decide_after_combiner_failure(self, decision: CombineDecision) -> CombineDecision:
        """Return the best-matching expert's answer when the combiner failed."""
        return CombineDecision(method=AnswerMethod.FALLBACK, chosen_answer=decision.chosen_answer)

"""An expert type's skill profile: one bit per calibration question (research layer).

Measured once per expert type (not per peer) from its default variant's traces; about
38 bytes for 300 questions. Any node can compute accuracy, which types fail together, and
how well a set of types covers the questions.
"""

from collections.abc import Sequence
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from guthi.domain.models.identifiers import ExpertTypeId, QuestionId


class SkillProfile(BaseModel):
    """Bit i is 1 when the type answered question_ids[i] correctly."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", ser_json_bytes="base64", val_json_bytes="base64"
    )

    schema_version: int = 1
    expert_type_id: ExpertTypeId = Field(min_length=1)
    question_ids: list[QuestionId]  # calibration questions, fixed order
    correct_bits: bytes  # one bit per question, least significant bit first

    @model_validator(mode="after")
    def _check_bit_count(self) -> Self:
        if len(self.correct_bits) != (len(self.question_ids) + 7) // 8:
            raise ValueError("correct_bits must hold one bit per question")
        return self

    @classmethod
    def from_results(
        cls,
        expert_type_id: ExpertTypeId,
        question_ids: Sequence[QuestionId],
        is_correct: Sequence[bool],
    ) -> "SkillProfile":
        """Pack one correct/incorrect result per question into bits."""
        if len(question_ids) != len(is_correct):
            raise ValueError("one result per question is needed")
        packed = bytearray((len(question_ids) + 7) // 8)
        for index, correct in enumerate(is_correct):
            if correct:
                packed[index // 8] |= 1 << (index % 8)
        return cls(
            expert_type_id=expert_type_id,
            question_ids=list(question_ids),
            correct_bits=bytes(packed),
        )

    def list_results(self) -> list[bool]:
        """One bool per question, in question order."""
        return [
            bool(self.correct_bits[index // 8] >> (index % 8) & 1)
            for index in range(len(self.question_ids))
        ]

    def compute_accuracy(self) -> float:
        """Share of calibration questions answered correctly."""
        results = self.list_results()
        return sum(results) / len(results) if results else 0.0


def compute_overlap(first: SkillProfile, second: SkillProfile) -> float:
    """Share of questions where both types are wrong: high means they fail together."""
    first_results, second_results = _aligned_results([first, second])
    pairs = list(zip(first_results, second_results, strict=True))
    return sum(1 for a, b in pairs if not a and not b) / len(pairs) if pairs else 0.0


def compute_coverage(profiles: Sequence[SkillProfile]) -> float:
    """Share of questions at least one of the types answers correctly."""
    if not profiles:
        return 0.0
    columns = _aligned_results(profiles)
    rows = list(zip(*columns, strict=True))
    return sum(1 for row in rows if any(row)) / len(rows) if rows else 0.0


def _aligned_results(profiles: Sequence[SkillProfile]) -> list[list[bool]]:
    """Results of every profile; all must cover the same questions in the same order."""
    question_ids = profiles[0].question_ids
    if any(profile.question_ids != question_ids for profile in profiles):
        raise ValueError("skill profiles must use the same calibration questions")
    return [profile.list_results() for profile in profiles]

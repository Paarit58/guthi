"""Answers: one expert's answer and the final answer returned to the user."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import ExpertTypeId, NodeId, QuestionId


class ExpertAnswer(BaseModel):
    """One host's answer with one expert (or the combiner)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: QuestionId = Field(min_length=1)
    node_id: NodeId = Field(min_length=1)
    expert_type_id: ExpertTypeId = Field(min_length=1)
    text: str
    output_tokens: int = Field(ge=0)
    latency_s: float = Field(ge=0)


class AnswerMethod(StrEnum):
    """How the final answer was produced."""

    DIRECT = "direct"  # one answer arrived
    AGREED = "agreed"  # all answers agreed, combiner skipped
    COMBINED = "combined"  # combiner wrote the answer
    FALLBACK = "fallback"  # combiner failed; best-matching expert's answer
    TIMEOUT = "timeout"  # no answer in time, or no host available


class FinalAnswer(BaseModel):
    """The answer returned to the user, with how it was made."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: QuestionId = Field(min_length=1)
    text: str
    method: AnswerMethod
    experts_asked: list[ExpertTypeId]
    experts_answered: list[ExpertTypeId]
    latency_s: float = Field(ge=0)

"""Body of POST /v1/generate (the reply is an ExpertAnswer)."""

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import ExpertTypeId, QuestionId


class GenerateRequest(BaseModel):
    """Answer with one expert, or with the combiner, within time_budget_s of arrival."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: QuestionId = Field(min_length=1)
    expert_type_id: ExpertTypeId = Field(min_length=1)
    system_prompt: str
    user_prompt: str = Field(min_length=1)
    time_budget_s: float = Field(ge=0)  # seconds, not a clock time: clocks differ

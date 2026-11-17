"""A user's question with its deadline and the region it was asked from."""

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import QuestionId, RegionId


class Question(BaseModel):
    """One question to answer within deadline_s."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: QuestionId = Field(min_length=1)
    text: str = Field(min_length=1)
    deadline_s: float = Field(default=20.0, gt=0)
    origin_region_id: RegionId = Field(min_length=1)

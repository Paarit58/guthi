"""Body of POST /v1/ask (the reply is a FinalAnswer)."""

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """A user's question; the node's default deadline applies when none is given."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    deadline_s: float | None = Field(default=None, gt=0)

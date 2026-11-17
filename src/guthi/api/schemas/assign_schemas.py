"""Body of POST /v1/assign: the coordinator pushes a new expert to a host."""

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.placement_plan import Assignment


class AssignRequest(BaseModel):
    """Load this expert; plans older than the host's current one are ignored."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assignment: Assignment
    plan_version: int = Field(ge=0)

"""What a client posts to the DHT under stats/<id>: questions asked per expert type."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId


class DemandStats(BaseModel):
    """One client's recent demand, used by placement to add copies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    node_id: NodeId = Field(min_length=1)
    region_id: RegionId = Field(min_length=1)
    questions_per_type: dict[ExpertTypeId, Annotated[int, Field(ge=0)]]  # last 5 minutes

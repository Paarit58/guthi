"""Bodies of POST /v1/join and POST /v1/leave."""

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import NodeId, RegionId
from guthi.domain.models.node_profile import HardwareProfile
from guthi.domain.models.placement_plan import Assignment


class JoinRequest(BaseModel):
    """A host asks the coordinator for an expert."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: NodeId = Field(min_length=1)
    address: str = Field(pattern=r"^https?://")
    region_id: RegionId = Field(min_length=1)
    hardware: HardwareProfile


class JoinResponse(BaseModel):
    """The host's assignment; null means stay client-only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assignment: Assignment | None


class LeaveRequest(BaseModel):
    """A node shuts down normally."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: NodeId = Field(min_length=1)

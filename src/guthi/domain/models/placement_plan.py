"""The coordinator's placement plan, posted to the DHT under plan."""

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId


class Assignment(BaseModel):
    """One host told to run one expert model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: NodeId = Field(min_length=1)
    expert_type_id: ExpertTypeId = Field(min_length=1)
    ollama_model: str = Field(min_length=1)


class PlacementPlan(BaseModel):
    """Who should host what, with a version number that grows on every change."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    version: int = Field(ge=0)
    assignments: list[Assignment]
    # Types that no host in the region can run.
    missing: dict[RegionId, list[ExpertTypeId]] = Field(default_factory=dict)

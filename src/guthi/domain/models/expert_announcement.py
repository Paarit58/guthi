"""What a host posts to the DHT under experts/<type>/<id> for each expert it runs."""

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId


class ExpertAnnouncement(BaseModel):
    """One running expert copy: where it is, how busy and how fast."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    node_id: NodeId = Field(min_length=1)
    address: str = Field(pattern=r"^https?://")
    region_id: RegionId = Field(min_length=1)
    expert_type_id: ExpertTypeId = Field(min_length=1)
    ollama_model: str = Field(min_length=1)
    queue_length: int = Field(ge=0)
    tokens_per_s: float = Field(gt=0)  # measured on this model once it runs
    plan_version: int = Field(ge=0)

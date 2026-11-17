"""A node's profile as posted to the DHT under nodes/<id>: address, roles and hardware."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import NodeId, RegionId


class Role(StrEnum):
    """A role a node can hold; every node is at least a client."""

    CLIENT = "client"
    HOST = "host"
    COORDINATOR = "coordinator"


class HardwareProfile(BaseModel):
    """What a node measured about itself at startup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    os_name: Literal["darwin", "windows", "linux"]
    ram_gb: float = Field(gt=0)
    accelerator: Literal["metal", "cuda", "rocm", "cpu"]
    model_memory_gb: float = Field(ge=0)  # memory this node may use for models
    tokens_per_s: float = Field(ge=0)  # self-benchmark: 64 tokens, median of 3; 0 if not run
    benchmark_model_memory_gb: float = Field(ge=0)  # size of the model used for the benchmark


class NodeProfile(BaseModel):
    """One node's entry on the DHT noticeboard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    node_id: NodeId = Field(min_length=1)
    address: str = Field(pattern=r"^https?://")  # "http://host:port"
    region_id: RegionId = Field(min_length=1)
    roles: frozenset[Role] = Field(min_length=1)
    share: bool  # the owner allows hosting
    hardware: HardwareProfile

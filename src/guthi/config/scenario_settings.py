"""An emulation or simulation scenario: which nodes, how they churn, and the workload."""

import math
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from guthi.config.node_settings import PlacementSettings
from guthi.domain.models.identifiers import RegionId


class NodeGroupSettings(BaseModel):
    """A group of identical virtual nodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(ge=1)
    region_id: RegionId = Field(min_length=1)
    hardware: str = Field(min_length=1)  # hardware preset name, e.g. mac_16 (step 7)
    coordinator: bool = False
    churn: bool = True  # whether these nodes go offline and come back


class ChurnSettings(BaseModel):
    """Online and offline periods, drawn from exponential distributions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mean_online_s: float = Field(gt=0)
    mean_offline_s: float = Field(gt=0)


class WorkloadSettings(BaseModel):
    """Which questions are asked, how often and from where."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rate_per_s: float = Field(gt=0)
    question_source: Literal["catalogue_examples", "benchmark_test"]
    region_mix: dict[RegionId, float] = Field(min_length=1)  # share of questions per region

    @model_validator(mode="after")
    def _check_region_mix_sums_to_one(self) -> Self:
        """The region shares are probabilities."""
        if any(share < 0 for share in self.region_mix.values()) or not math.isclose(
            sum(self.region_mix.values()), 1.0, abs_tol=1e-6
        ):
            raise ValueError("region_mix shares must be non-negative and sum to 1")
        return self


class ScenarioSettings(BaseModel):
    """One experiment scenario (configs/scenarios/*.yaml)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["emulate", "simulate"]
    seed: int
    duration_s: float = Field(gt=0)
    nodes: list[NodeGroupSettings] = Field(min_length=1)
    churn: ChurnSettings
    workload: WorkloadSettings
    placement: PlacementSettings = PlacementSettings()

    @model_validator(mode="after")
    def _check_exactly_one_coordinator(self) -> Self:
        """The MVP has one coordinator, the bootstrap node."""
        coordinator_count = sum(group.count for group in self.nodes if group.coordinator)
        if coordinator_count != 1:
            raise ValueError(f"a scenario needs exactly 1 coordinator, found {coordinator_count}")
        return self

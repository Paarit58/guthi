"""An emulation or simulation scenario: which nodes, how they churn, and the workload."""

import math
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from guthi.config.node_settings import (
    EmbedderSettings,
    ModelServerSettings,
    PlacementSettings,
    RoutingSettings,
)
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
    is_enabled: bool = True  # false: no node ever leaves (0% churn)

    @property
    def offline_share(self) -> float:
        """Expected share of time a churning node is offline."""
        if not self.is_enabled:
            return 0.0
        return self.mean_offline_s / (self.mean_online_s + self.mean_offline_s)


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


class NetworkSettings(BaseModel):
    """Emulated network imperfections on top of the region delays."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    jitter_ratio: float = Field(default=0.1, ge=0)  # standard deviation / delay
    loss_rate: float = Field(default=0.0, ge=0, lt=1)
    delay_multiplier: float = Field(default=1.0, ge=0)  # x3: tripled; 0: no network (B4)


class HardwareClass(BaseModel):
    """One kind of virtual machine (configs/hardware_classes.yaml)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accelerator: Literal["metal", "cuda", "rocm", "cpu"]
    model_memory_gb: float = Field(gt=0)
    speed_factor: float = Field(gt=0)  # answer time relative to mac_16 (1.0)


class HardwareClassCatalogue(BaseModel):
    """All hardware classes and the speed of the reference class."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference_tokens_per_s: float = Field(gt=0)  # this machine on the smallest expert
    reference_model_memory_gb: float = Field(default=1.0, gt=0)  # that expert's size
    classes: dict[str, HardwareClass] = Field(min_length=1)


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
    routing: RoutingSettings = RoutingSettings()  # deadline etc. for every node
    network: NetworkSettings = NetworkSettings()
    registry_kind: Literal["hivemind", "relay"] = "hivemind"  # relay: no Hivemind (Windows)
    model_server: ModelServerSettings = ModelServerSettings()  # replay for quick runs and CI
    embedder: EmbedderSettings = EmbedderSettings()
    regions_file: Path = Path("configs/regions.yaml")
    hardware_classes_file: Path = Path("configs/hardware_classes.yaml")
    catalogue_file: Path = Path("catalogue/experts.yaml")
    traces_directory: Path = Path("data/traces")  # simulation replays these answers
    model_load_s: float = Field(default=10.0, ge=0)  # simulation: time to load an assigned model
    # Simulation speeds: absolute (traces' speed x class factor) or like emulation, where the
    # scenario's fastest class runs at the reference speed (validation, decisions D55).
    speed_reference: Literal["absolute", "fastest_class"] = "absolute"

    @model_validator(mode="after")
    def _check_exactly_one_coordinator(self) -> Self:
        """The MVP has one coordinator, the bootstrap node."""
        coordinator_count = sum(group.count for group in self.nodes if group.coordinator)
        if coordinator_count != 1:
            raise ValueError(f"a scenario needs exactly 1 coordinator, found {coordinator_count}")
        return self

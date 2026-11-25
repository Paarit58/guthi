"""Settings of one real node, validated at startup; fields match configs/node.example.yaml."""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from guthi.domain.models.identifiers import RegionId
from guthi.domain.models.node_profile import Role


class ModelServerSettings(BaseModel):
    """Which model server runs the experts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["ollama", "replay"] = "ollama"
    url: str = "http://127.0.0.1:11434"  # Ollama's default local address
    max_loaded_models: int = Field(default=2, ge=1)  # assigned expert + one during a swap
    replay_file: Path | None = None  # JSON lines of recorded answers (kind: replay)


class RegistrySettings(BaseModel):
    """Which DHT noticeboard the node uses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # in_memory: one process only; relay: the coordinator keeps it (no Hivemind, e.g. Windows)
    kind: Literal["hivemind", "in_memory", "relay"] = "hivemind"
    relay_address: str | None = None  # the coordinator's address, for kind relay


class DhtSettings(BaseModel):
    """Where this node's Hivemind DHT peer listens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    listen_addresses: list[str] = Field(default_factory=lambda: ["/ip4/0.0.0.0/tcp/0"])


class EmulationSettings(BaseModel):
    """Set only on emulated nodes: network delay and hardware speed of a virtual machine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    speed_factor: float = Field(default=1.0, gt=0)  # answers take compute_s x this
    address_regions: dict[str, RegionId] = Field(default_factory=dict)  # every node's region
    jitter_ratio: float = Field(default=0.1, ge=0)  # standard deviation / delay
    loss_rate: float = Field(default=0.0, ge=0, lt=1)
    seed: int = 0


class RoutingSettings(BaseModel):
    """Client routing and combining parameters (how-it-works.md, All parameters)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    deadline_s: float = Field(default=20, gt=0)  # room for experts plus synthesis
    combiner_reserve_s: float = Field(default=6, ge=0)  # time for the combiner to read and write
    max_expert_types: int = Field(default=3, ge=1)  # more adds compute with little gain
    min_expert_types: int = Field(default=2, ge=1)  # add general below this; 1 = baseline B2
    selection_rule: Literal["ratio", "gap"] = "ratio"  # default fixed in step 8
    selection_ratio: float = Field(default=0.8, gt=0, le=1)  # keep scores >= ratio x best
    selection_gap: float = Field(default=0.05, ge=0)  # keep scores >= best - gap
    agreement_similarity: float = Field(default=0.9, gt=0, le=1)  # skip combiner above this
    penalty_box_s: float = Field(default=30, ge=0)  # skip a host this long after a failure
    # similarity: match expert types by example questions; accuracy: Avengers-style routing to
    # the most accurate models for the question's topic cluster (needs a routing profile, D69).
    method: Literal["similarity", "accuracy"] = "similarity"
    team_size: int = Field(default=2, ge=1)  # accuracy routing: models asked per question

    @model_validator(mode="after")
    def _check_combiner_reserve_fits_deadline(self) -> Self:
        """The experts need some time before the combiner reserve starts."""
        if self.combiner_reserve_s >= self.deadline_s:
            raise ValueError("combiner_reserve_s must be shorter than deadline_s")
        return self


class HostSettings(BaseModel):
    """Host behaviour."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    safety_cap_tokens: int = Field(default=1024, gt=0)  # stops runaway loops only


class PlacementSettings(BaseModel):
    """Coordinator placement parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # team_coverage: place the models the accuracy router needs (needs a routing profile, D74).
    policy: Literal["gap_filling", "random", "coverage", "team_coverage"] = "gap_filling"
    combiners_required: int = Field(default=2, ge=0)  # one combiner is a single point of failure
    # team_coverage: combiner calls per question (disagreeing teams), for combiner copies.
    combiner_calls_per_question: float = Field(default=0.26, ge=0)
    demand_window_s: float = Field(default=3600, gt=0)  # last hour of demand for extra copies


class HardwareSettings(BaseModel):
    """Optional overrides of what the node measures about itself (tests, emulation)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accelerator: Literal["auto", "metal", "cuda", "rocm", "cpu"] = "auto"
    gpu_memory_gb: float | None = Field(default=None, gt=0)  # needed for cuda/rocm
    model_memory_gb: float | None = Field(default=None, ge=0)  # skip the memory rule
    tokens_per_s: float | None = Field(default=None, ge=0)  # skip the self-benchmark
    benchmark_model_memory_gb: float | None = Field(default=None, gt=0)  # with tokens_per_s


class EmbedderSettings(BaseModel):
    """Which embedder turns questions and examples into vectors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["sentence_transformer", "hashing"] = "sentence_transformer"
    model_name: str = "all-MiniLM-L6-v2"  # about 90 MB, runs on CPU


class LoggingSettings(BaseModel):
    """Where and how much the node logs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    directory: Path = Path("data/logs")
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class NodeSettings(BaseSettings):
    """Everything one node needs to start; GUTHI_ environment variables override fields."""

    model_config = SettingsConfigDict(
        env_prefix="GUTHI_",
        env_nested_delimiter="__",
        frozen=True,
        extra="forbid",
    )

    swarm_name: str = Field(default="guthi-dev", min_length=1)  # prefix for every DHT key
    node_id: str = Field(default="auto", min_length=1)  # "auto": created and stored on first run
    region_id: RegionId = Field(default=RegionId("ktm"), min_length=1)
    listen_host: str = "127.0.0.1"  # address the HTTP API binds to and announces
    port: int = Field(default=8100, ge=1, le=65535)
    data_directory: Path = Path("data")  # node id file and expert vector cache
    share: bool = True  # the owner allows hosting
    coordinator: bool = False  # true on the bootstrap node
    roles: Literal["auto"] | frozenset[Role] = "auto"  # or a fixed set, e.g. [client]
    bootstrap_addresses: list[str] = Field(default_factory=list)  # DHT multiaddresses
    regions_file: Path | None = None  # round-trip times between regions (configs/regions.yaml)
    dht: DhtSettings = DhtSettings()
    hardware: HardwareSettings = HardwareSettings()
    embedder: EmbedderSettings = EmbedderSettings()
    model_server: ModelServerSettings = ModelServerSettings()
    registry: RegistrySettings = RegistrySettings()
    routing: RoutingSettings = RoutingSettings()
    host: HostSettings = HostSettings()
    placement: PlacementSettings = PlacementSettings()
    logging: LoggingSettings = LoggingSettings()
    emulation: EmulationSettings | None = None  # set by guthi emulate for virtual nodes

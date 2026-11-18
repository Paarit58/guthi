"""Settings of benchmark sampling, trace collection and the trace report (step 8)."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Split = Literal["calibration", "test"]


def _list_default_combiner_splits() -> list[Split]:
    return ["test", "calibration"]  # test first, if short of time


class EvaluationSettings(BaseModel):
    """configs/evaluation.yaml; every size is a setting so it can grow if the machine copes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 2026  # fixed sampling seed: the same questions every time
    calibration_per_set: int = Field(default=100, ge=1)
    test_per_set: int = Field(default=300, ge=1)
    catalogue_file: Path = Path("catalogue/experts.yaml")
    traces_directory: Path = Path("data/traces")
    reports_directory: Path = Path("data/reports")
    ollama_url: str = "http://127.0.0.1:11434"
    embedder_kind: Literal["sentence_transformer", "hashing"] = "sentence_transformer"
    safety_cap_tokens: int = Field(default=1024, gt=0)
    combiner_splits: list[Split] = Field(default_factory=_list_default_combiner_splits)
    selection_rule: Literal["ratio", "gap"] = "ratio"  # used for combiner sets
    selection_ratio: float = Field(default=0.8, gt=0, le=1)
    selection_gap: float = Field(default=0.05, ge=0)

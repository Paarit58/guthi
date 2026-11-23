"""Settings of benchmark sampling, trace collection and the trace report (step 8)."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Split = Literal["calibration", "test"]


QuestionSet = Literal["gsm8k", "general", "medical", "logic"]


def _list_default_question_sets() -> list[QuestionSet]:
    return ["gsm8k", "general", "medical"]


def _list_default_combiner_splits() -> list[Split]:
    return ["test", "calibration"]  # test first, if short of time


class EvaluationSettings(BaseModel):
    """configs/evaluation.yaml; every size is a setting so it can grow if the machine copes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 2026  # fixed sampling seed: the same questions every time
    # Areas to sample: gsm8k (math), general (knowledge), medical, logic (BIG-Bench Hard).
    question_sets: list[QuestionSet] = Field(default_factory=_list_default_question_sets)
    is_arc_included: bool = False  # add ARC-Challenge to the general (knowledge) set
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
    # Models to trace; empty = every expert variant in the catalogue (decisions D71).
    trace_models: list[str] = Field(default_factory=list)
    # Single-model baselines traced on the test questions only, e.g. qwen3:14b (D71).
    baseline_models: list[str] = Field(default_factory=list)
    # Baselines answer only the first N test questions of each area (None: all of them).
    baseline_test_per_set: int | None = Field(default=None, ge=1)
    # Accuracy routing (D69): topic clusters, smoothing and team size.
    routing_cluster_count: int = Field(default=20, ge=1)
    routing_smoothing_questions: float = Field(default=5.0, ge=0)
    routing_unfamiliar_below_similarity: float = Field(default=0.2, ge=-1, le=1)
    team_size: int = Field(default=2, ge=1)
    routing_method: Literal["similarity", "accuracy"] = "similarity"

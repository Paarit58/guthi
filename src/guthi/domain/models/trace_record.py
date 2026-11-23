"""One model's recorded answer to one benchmark question (or one combiner run)."""

from pydantic import BaseModel, ConfigDict, Field

from guthi.domain.models.identifiers import ExpertTypeId, QuestionId


class TraceRecord(BaseModel):
    """Recorded once at temperature 0; replayed by the simulator and used for accuracy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: QuestionId = Field(min_length=1)
    benchmark: str = Field(min_length=1)
    expert_type_id: ExpertTypeId = Field(min_length=1)  # "combiner" for combiner records
    ollama_model: str = Field(min_length=1)
    text: str
    is_correct: bool
    prompt_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    compute_s: float = Field(ge=0)
    combined_expert_type_ids: list[ExpertTypeId] = Field(default_factory=list)  # combiner only
    # Combiner only, accuracy routing (D69): the exact models whose answers were combined.
    combined_ollama_models: list[str] = Field(default_factory=list)

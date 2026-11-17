"""ModelServer: something that loads expert models and generates answers with them."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class GenerateResult(BaseModel):
    """One generated answer and what it cost."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    prompt_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    compute_s: float = Field(ge=0)  # time the model spent on prompt and answer


class ModelServer(Protocol):
    """Runs expert models; adapters raise ModelServerError on failure."""

    async def ensure_loaded(self, ollama_model: str) -> None:
        """Make sure the model is available and in memory (pull it if missing)."""
        ...

    async def unload(self, ollama_model: str) -> None:
        """Free the model's memory."""
        ...

    async def generate(
        self, ollama_model: str, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> GenerateResult:
        """Generate one answer at temperature 0, stopping at max_tokens."""
        ...

    async def loaded_models(self) -> list[str]:
        """Return the models currently in memory."""
        ...

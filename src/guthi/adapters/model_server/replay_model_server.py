"""ReplayModelServer: returns recorded answers after their recorded compute time.

Lets the whole swarm run in tests, CI and simulation with no model installed.
"""

import json
from collections.abc import Mapping
from pathlib import Path

from guthi.domain.errors import ModelServerError
from guthi.ports.clock import Clock
from guthi.ports.model_server import GenerateResult


class ReplayModelServer:
    """Answers (model, user prompt) from recordings, waiting compute_s x speed_factor."""

    def __init__(
        self,
        recordings: Mapping[tuple[str, str], GenerateResult],
        clock: Clock,
        speed_factor: float = 1.0,
        default_result: GenerateResult | None = None,
    ) -> None:
        self._recordings = dict(recordings)
        self._clock = clock
        self._speed_factor = speed_factor
        self._default_result = default_result  # used when no recording matches
        self._loaded: list[str] = []

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        clock: Clock,
        speed_factor: float = 1.0,
        default_result: GenerateResult | None = None,
    ) -> "ReplayModelServer":
        """Load recordings from JSON lines with ollama_model, user_prompt and the result."""
        recordings: dict[tuple[str, str], GenerateResult] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record.pop("ollama_model"), record.pop("user_prompt"))
            recordings[key] = GenerateResult.model_validate(record)
        return cls(recordings, clock, speed_factor, default_result)

    async def ensure_loaded(self, ollama_model: str) -> None:
        """Mark the model as loaded."""
        if ollama_model not in self._loaded:
            self._loaded.append(ollama_model)

    async def unload(self, ollama_model: str) -> None:
        """Mark the model as unloaded."""
        if ollama_model in self._loaded:
            self._loaded.remove(ollama_model)

    async def generate(
        self, ollama_model: str, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> GenerateResult:
        """Return the recording for (model, user prompt) after its scaled compute time."""
        result = self._recordings.get((ollama_model, user_prompt), self._default_result)
        if result is None:
            raise ModelServerError(f"no recording for {ollama_model} and this prompt")
        await self._clock.sleep(result.compute_s * self._speed_factor)
        return result

    async def loaded_models(self) -> list[str]:
        """Return the models marked as loaded."""
        return list(self._loaded)

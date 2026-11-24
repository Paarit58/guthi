"""OllamaModelServer: runs expert models through Ollama's HTTP API."""

from typing import Any

import httpx

from guthi.domain.errors import ModelServerError
from guthi.ports.model_server import GenerateResult

_NANOSECONDS_PER_SECOND = 1e9
# Markers that end a reasoning section leaked into the answer: qwen3 thinking builds use
# </think>, MedGemma 1.5 uses <unused95> (after "<unused94> thought").
_END_OF_REASONING_MARKERS = ("</think>", "<unused95>")


def remove_reasoning(text: str) -> str:
    """Drop a reasoning section that leaked into the answer (everything up to its end marker).

    Some models reason even when asked not to and put their reasoning in the answer text:
    the qwen3 2507 thinking builds (D59) and MedGemma 1.5 (D61). Only the part after the
    last end marker is the answer.
    """
    for marker in _END_OF_REASONING_MARKERS:
        if marker in text:
            text = text.rsplit(marker, 1)[1]
    return text.strip()


class OllamaModelServer:
    """Calls /api/chat (temperature 0, no streaming, thinking off for qwen3), /api/ps,
    /api/tags and /api/pull. Loaded models are kept in memory (keep_alive -1) until
    unload() is called; the node also sets OLLAMA_MAX_LOADED_MODELS."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str = "http://127.0.0.1:11434",
        request_timeout_s: float = 120.0,
        pull_timeout_s: float | None = None,
    ) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._request_timeout_s = request_timeout_s
        self._pull_timeout_s = pull_timeout_s  # None: a large pull may take many minutes

    async def ensure_loaded(self, ollama_model: str) -> None:
        """Pull the model if missing, then warm it with a one-token request."""
        tags = await self._send("GET", "/api/tags", None, self._request_timeout_s)
        available = {entry.get("name") for entry in tags.get("models", [])}
        if ollama_model not in available:
            await self._send(
                "POST", "/api/pull", {"model": ollama_model, "stream": False}, self._pull_timeout_s
            )
        await self.generate(ollama_model, "", "Hi", max_tokens=1)

    async def unload(self, ollama_model: str) -> None:
        """Ask Ollama to free the model now."""
        await self._send(
            "POST",
            "/api/generate",
            {"model": ollama_model, "keep_alive": 0},
            self._request_timeout_s,
        )

    async def generate(
        self, ollama_model: str, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> GenerateResult:
        """Generate one answer; compute_s is Ollama's prompt plus answer time."""
        messages = [{"role": "user", "content": user_prompt}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        body: dict[str, Any] = {
            "model": ollama_model,
            "messages": messages,
            "stream": False,
            "keep_alive": -1,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }
        if ollama_model.startswith("qwen3"):
            body["think"] = False
        reply = await self._send("POST", "/api/chat", body, self._request_timeout_s)
        try:
            text = reply["message"]["content"]
        except (KeyError, TypeError) as error:
            raise ModelServerError(f"Ollama reply for {ollama_model} has no message") from error
        compute_ns = reply.get("prompt_eval_duration", 0) + reply.get("eval_duration", 0)
        return GenerateResult(
            text=remove_reasoning(text),
            prompt_tokens=reply.get("prompt_eval_count", 0),
            output_tokens=reply.get("eval_count", 0),
            compute_s=compute_ns / _NANOSECONDS_PER_SECOND,
        )

    async def loaded_models(self) -> list[str]:
        """Return the names of the models in memory."""
        reply = await self._send("GET", "/api/ps", None, self._request_timeout_s)
        return [entry["name"] for entry in reply.get("models", []) if "name" in entry]

    async def _send(
        self, method: str, path: str, body: dict[str, Any] | None, timeout_s: float | None
    ) -> dict[str, Any]:
        """Send one request and return the JSON reply; failures become ModelServerError."""
        try:
            response = await self._client.request(
                method, self._base_url + path, json=body, timeout=timeout_s
            )
            response.raise_for_status()
            reply = response.json()
        except httpx.HTTPStatusError as error:
            raise ModelServerError(
                f"Ollama {path} replied {error.response.status_code}: {error.response.text[:200]}",
                status_code=error.response.status_code,
            ) from error
        except (httpx.HTTPError, ValueError) as error:
            raise ModelServerError(f"Ollama {path} failed: {error!r}") from error
        if not isinstance(reply, dict):
            raise ModelServerError(f"Ollama {path} replied with {type(reply).__name__}")
        return reply

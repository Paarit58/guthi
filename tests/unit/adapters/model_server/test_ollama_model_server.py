"""Tests for OllamaModelServer: mocked HTTP, plus one real-Ollama check."""

import json
import os

import httpx
import pytest

from guthi.adapters.model_server.ollama_model_server import OllamaModelServer
from guthi.domain.errors import ModelServerError

CHAT_REPLY = {
    "message": {"role": "assistant", "content": "Answer: 4"},
    "prompt_eval_count": 20,
    "eval_count": 5,
    "prompt_eval_duration": 500_000_000,
    "eval_duration": 1_500_000_000,
}


class FakeOllama:
    """Records requests and answers like Ollama."""

    def __init__(self, available: list[str]) -> None:
        self.available = available
        self.requests: list[tuple[str, str, dict]] = []  # type: ignore[type-arg]

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request.method, request.url.path, body))
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in self.available]})
        if request.url.path == "/api/pull":
            self.available.append(body["model"])
            return httpx.Response(200, json={"status": "success"})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json=CHAT_REPLY)
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404, text="not found")

    def paths(self) -> list[str]:
        return [path for _, path, _ in self.requests]


def make_server(fake: FakeOllama) -> OllamaModelServer:
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
    return OllamaModelServer(client, base_url="http://ollama:11434/")


async def test_generates_with_temperature_zero_and_thinking_off_for_qwen3() -> None:
    fake = FakeOllama([])

    result = await make_server(fake).generate("qwen3:4b", "system", "2 + 2?", max_tokens=64)

    _, _, body = fake.requests[0]
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"] == {"temperature": 0, "num_predict": 64}
    assert body["messages"][0] == {"role": "system", "content": "system"}
    assert result.text == "Answer: 4"
    assert (result.prompt_tokens, result.output_tokens) == (20, 5)
    assert result.compute_s == pytest.approx(2.0)


async def test_does_not_send_think_for_other_models() -> None:
    fake = FakeOllama([])

    await make_server(fake).generate("qwen2-math:1.5b", "", "2 + 2?", max_tokens=8)

    _, _, body = fake.requests[0]
    assert "think" not in body
    assert [m["role"] for m in body["messages"]] == ["user"]


async def test_pulls_missing_model_then_warms_it() -> None:
    fake = FakeOllama([])

    await make_server(fake).ensure_loaded("qwen2-math:1.5b")

    assert fake.paths() == ["/api/tags", "/api/pull", "/api/chat"]
    assert fake.requests[2][2]["options"]["num_predict"] == 1


async def test_skips_pull_when_model_is_present() -> None:
    fake = FakeOllama(["qwen2-math:1.5b"])

    await make_server(fake).ensure_loaded("qwen2-math:1.5b")

    assert fake.paths() == ["/api/tags", "/api/chat"]


async def test_lists_loaded_models_and_unloads() -> None:
    fake = FakeOllama([])
    server = make_server(fake)

    assert await server.loaded_models() == ["qwen3:4b"]
    await server.unload("qwen3:4b")
    assert fake.requests[-1][2] == {"model": "qwen3:4b", "keep_alive": 0}


async def test_raises_model_server_error_on_http_error() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500, text="boom"))
    )

    with pytest.raises(ModelServerError, match="500"):
        await OllamaModelServer(client).generate("qwen3:4b", "", "hi", max_tokens=1)


async def test_raises_model_server_error_when_ollama_is_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with pytest.raises(ModelServerError):
        await OllamaModelServer(client).loaded_models()


@pytest.mark.ollama
async def test_answers_with_a_real_ollama() -> None:
    model = os.environ.get("GUTHI_TEST_OLLAMA_MODEL", "qwen2-math:1.5b")
    async with httpx.AsyncClient() as client:
        server = OllamaModelServer(client)
        await server.ensure_loaded(model)

        # Room to finish: small math models explain their steps before the answer.
        result = await server.generate(
            model,
            "Answer the question clearly and correctly. End with 'Answer: <value>'.",
            "What is 2 + 2?",
            max_tokens=256,
        )

    assert "4" in result.text
    assert 0 < result.output_tokens <= 256
    assert result.compute_s > 0


def test_removes_reasoning_that_leaked_into_the_answer() -> None:
    from guthi.adapters.model_server.ollama_model_server import remove_reasoning

    assert (
        remove_reasoning("Okay, let me think... 180 - 18 = 162.\n</think>\n\nAnswer: 162")
        == "Answer: 162"
    )
    assert remove_reasoning("<think>hmm</think>Answer: B") == "Answer: B"
    assert remove_reasoning("Answer: 4") == "Answer: 4"
    medgemma = (
        "<unused94> thought\n1. Identify the question...<unused95>"
        "A cold lasts 7 to 10 days.\n\nAnswer: 7-10 days"
    )
    assert remove_reasoning(medgemma) == "A cold lasts 7 to 10 days.\n\nAnswer: 7-10 days"

"""Tests for ReplayModelServer."""

import json
from pathlib import Path

import pytest

from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.domain.errors import ModelServerError
from guthi.ports.model_server import GenerateResult

from tests.fakes import FakeClock

RESULT = GenerateResult(text="Answer: 162", prompt_tokens=30, output_tokens=40, compute_s=4.0)


async def test_returns_recording_after_scaled_compute_time() -> None:
    clock = FakeClock()
    server = ReplayModelServer({("math:1", "pens?"): RESULT}, clock, speed_factor=2.5)

    result = await server.generate("math:1", "system", "pens?", max_tokens=1024)

    assert result == RESULT
    assert clock.slept_s == [10.0]


async def test_uses_default_result_when_nothing_is_recorded() -> None:
    server = ReplayModelServer({}, FakeClock(), default_result=RESULT)

    assert await server.generate("any", "", "other", max_tokens=10) == RESULT


async def test_raises_when_nothing_is_recorded_and_no_default() -> None:
    with pytest.raises(ModelServerError):
        await ReplayModelServer({}, FakeClock()).generate("any", "", "q", max_tokens=10)


async def test_tracks_loaded_models() -> None:
    server = ReplayModelServer({}, FakeClock())
    await server.ensure_loaded("a")
    await server.ensure_loaded("b")
    await server.ensure_loaded("a")
    await server.unload("a")

    assert await server.loaded_models() == ["b"]


async def test_loads_recordings_from_json_lines(tmp_path: Path) -> None:
    path = tmp_path / "recordings.jsonl"
    record = {"ollama_model": "math:1", "user_prompt": "pens?", **RESULT.model_dump()}
    path.write_text(json.dumps(record) + "\n\n", encoding="utf-8")

    server = ReplayModelServer.from_jsonl(path, FakeClock())

    assert await server.generate("math:1", "", "pens?", max_tokens=10) == RESULT

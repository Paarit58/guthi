"""Tests for guthi ask and guthi node option handling."""

import httpx
import pytest
from typer.testing import CliRunner

from guthi.cli.main import app


def test_prints_the_final_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, json: dict, timeout: float) -> httpx.Response:  # type: ignore[type-arg]
        assert url == "http://n:8100/v1/ask"
        assert json == {"text": "2 + 2?", "deadline_s": 5.0}
        return httpx.Response(
            200,
            json={
                "text": "Answer: 4",
                "method": "agreed",
                "experts_asked": ["math", "general"],
                "experts_answered": ["math", "general"],
                "latency_s": 1.2,
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    result = CliRunner().invoke(
        app, ["ask", "2 + 2?", "--node", "http://n:8100", "--deadline", "5"]
    )

    assert result.exit_code == 0
    assert result.stdout.startswith("Answer: 4")


def test_fails_cleanly_when_node_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, json: dict, timeout: float) -> httpx.Response:  # type: ignore[type-arg]
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", fake_post)

    result = CliRunner().invoke(app, ["ask", "hi"])

    assert result.exit_code == 1


def test_node_rejects_a_bad_share_value() -> None:
    result = CliRunner().invoke(app, ["node", "--share", "maybe"])

    assert result.exit_code != 0


def test_traces_finish_refuses_while_answers_are_missing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    import yaml

    from tests.unit.evaluation.test_trace_pipeline import QUESTION

    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / "questions.jsonl").write_text(
        json.dumps(QUESTION.model_dump(mode="json")) + "\n"
    )
    config = tmp_path / "evaluation.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "traces_directory": str(tmp_path / "traces"),
                "catalogue_file": "catalogue/experts_pool.yaml",
            }
        )
    )

    result = CliRunner().invoke(app, ["evaluate", "traces", "--config", str(config), "--finish"])

    assert result.exit_code != 0
    assert "answers still missing" in result.output


def test_traces_rejects_a_model_outside_the_plan(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import yaml

    config = tmp_path / "evaluation.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "traces_directory": str(tmp_path / "traces"),
                "catalogue_file": "catalogue/experts_pool.yaml",
            }
        )
    )
    import json

    from tests.unit.evaluation.test_trace_pipeline import QUESTION

    (tmp_path / "traces").mkdir()  # a saved question, so nothing is downloaded
    (tmp_path / "traces" / "questions.jsonl").write_text(
        json.dumps(QUESTION.model_dump(mode="json")) + "\n"
    )

    result = CliRunner().invoke(
        app, ["evaluate", "traces", "--config", str(config), "--models", "nope:1b"]
    )

    assert result.exit_code != 0

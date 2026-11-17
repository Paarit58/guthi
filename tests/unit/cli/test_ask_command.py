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

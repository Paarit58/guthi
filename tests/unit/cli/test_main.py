"""Tests for the guthi command group."""

from importlib.metadata import version

from typer.testing import CliRunner

from guthi.cli.main import app


def test_prints_version_when_version_option_given() -> None:
    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"guthi {version('guthi')}"

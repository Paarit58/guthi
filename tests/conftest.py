"""Shared pytest fixtures for all guthi tests."""

import os
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def clear_guthi_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove GUTHI_ variables so a developer's shell never changes test results."""
    for name in list(os.environ):
        if name.startswith("GUTHI_"):
            monkeypatch.delenv(name)


@pytest.fixture
def repository_root() -> Path:
    """The root folder of the repository."""
    return REPOSITORY_ROOT

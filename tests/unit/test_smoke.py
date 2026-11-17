"""The package imports and exposes its command group."""

from guthi.cli.main import app


def test_package_imports_when_installed() -> None:
    assert app.info.name == "guthi"

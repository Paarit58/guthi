# Step 1: Skeleton and tooling

## Goal
Create the empty project so every later step only adds code. CI must prove the
project installs and passes checks on Ubuntu, macOS and Windows.

## Read first
- docs/design/technical-implementation.md: sections "Repository structure",
  "Tech stack", "Code conventions"

## Create
- pyproject.toml (package name guthi, Python >= 3.11, hatchling build, uv)
  - dependencies: fastapi, uvicorn, httpx, pydantic, pydantic-settings, pyyaml,
    typer, psutil, structlog, numpy
  - optional groups: dht = [hivemind]; embed = [sentence-transformers];
    sim = [simpy, pandas, pyarrow, matplotlib, datasets];
    dev = [pytest, pytest-asyncio, hypothesis, pytest-cov, ruff, mypy,
           import-linter, pre-commit]
  - tool config: ruff (rules E,F,I,UP,B,SIM,ASYNC; line length 100), mypy
    (strict for guthi.domain and guthi.ports), pytest (asyncio mode auto,
    marker "ollama"), import-linter contracts (below)
- The full src/guthi/ folder tree from the design doc, each package with an
  __init__.py and a one-line module docstring. No logic yet.
- tests/unit, tests/integration, tests/conftest.py, one trivial passing test.
- .pre-commit-config.yaml (ruff, ruff-format, mypy).
- .github/workflows/ci.yml: matrix ubuntu-latest, macos-latest, windows-latest;
  steps: install uv, uv sync with the dev extra (add the dht extra on Linux
  and macOS; on Windows only if hivemind installs), then ruff, mypy,
  lint-imports, pytest.
- .gitattributes (text=auto eol=lf), .gitignore (data/, .venv/, caches).
- README.md: one paragraph + how to install and run checks.
- src/guthi/cli/main.py: a typer app named guthi with a --version option.

## Import-linter contracts
1. guthi.domain may not import any other guthi package.
2. guthi.ports may import only guthi.domain.
3. guthi.services may not import guthi.adapters, guthi.api or guthi.cli.

## Out of scope
Any domain logic, adapters or services.

## Done when
- uv run pytest, uv run ruff check ., uv run mypy src, uv run lint-imports all pass.
- uv run guthi --version prints the version.
- CI is green on all three operating systems.

# Guthi

Guthi is a peer-to-peer swarm of small expert language models. Every computer runs the
same program: a coordinator places expert models (math, code, medical, general, and a
combiner) on capable nodes, and each user's own node matches a question to experts, asks
the best hosts in parallel, and has a combiner model write one final answer. A Hivemind
DHT is the shared noticeboard; all real work is direct HTTP, and models run in Ollama.
The design is in [docs/design/](docs/design/).

## Install

Needs [uv](https://docs.astral.sh/uv/). Python 3.11 is pinned in `.python-version`.

```sh
uv sync --extra dev --extra dht   # on Windows: uv sync --extra dev (no hivemind wheels)
uv run guthi --version
```

Other extras: `embed` (sentence-transformers) and `sim` (SimPy, pandas, plots).

## Checks

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run lint-imports
uv run pre-commit install        # run the checks before every commit
```

# Guthi

Guthi is a peer-to-peer swarm of small expert language models. Every computer runs
the same program. A coordinator places expert models on capable nodes; each user's
own node matches a question to experts, asks the best hosts in parallel, and a
combiner model writes one final answer. The DHT (Hivemind) is the shared noticeboard;
all real work is direct HTTP. Models run in Ollama. Python 3.11+, managed with uv.

## Where things are
- Logic, flows, prompts, parameters: docs/design/how-it-works.md (source of truth)
- Libraries, repository structure, code conventions: docs/design/technical-implementation.md
  (if it disagrees with how-it-works.md, how-it-works.md wins)
- Decisions not fixed by the tasks or design docs, with reasons: docs/decisions.md
  (add every new one there; Paarit reviews them at the end)
- The current task group: one or more docs/tasks/step-XX-*.md files built together
  (groups: 1+2, 3+4, 5, 6+7, 8+9, 10+11+12)

## Layer rules (enforced by import-linter)
- src/guthi/domain: pure rules and data. No I/O, no network, no Ollama, no Hivemind,
  no FastAPI, no SimPy. Synchronous. Time via a Clock, randomness via a passed-in
  seeded numpy Generator.
- src/guthi/ports: Protocols only (ModelServer, Registry, Transport, Embedder, Clock).
- src/guthi/services: role workflows; import domain and ports only, never adapters.
- src/guthi/adapters, api, cli: concrete technology and wiring.
- Adapters are chosen only in composition roots: node_runtime.py, swarm_launcher.py,
  simulation_engine.py.

## Naming
- One main concept per file; file named after it (host_selector.py -> HostSelector).
- Services end in Service, policies in Policy, ports named by capability,
  adapters = technology + port (OllamaModelServer).
- Functions start with a verb. Booleans start with is_/has_/should_/can_.
- Every quantity has a unit suffix: _s, _ms, _gb, _tokens.
- IDs are NewType (NodeId, ExpertTypeId), never bare str. No abbreviations.
- Every module starts with a one-line docstring of its responsibility.

## Commands
- Python is pinned to 3.11 in .python-version (hivemind and torch lag new Python releases).
- Tests: uv run pytest
- Lint and format: uv run ruff check . && uv run ruff format --check .
- Types: uv run mypy src
- Layer rules: uv run lint-imports

## How to work
- Work only on the current task group. Do not change files outside its scope.
- Write one plan for the whole group before code. For domain code, write tests first.
- A group is done only when the acceptance checks of every task in it pass.
  One branch and one pull request per group.
- Cross-platform: pathlib only, no shell commands, subprocess with sys.executable.
- Never call a real Ollama in unit or integration tests; use ReplayModelServer.
  Tests that need Ollama are marked @pytest.mark.ollama.
- If a design decision must change, say so and update docs/design in the same change.
- Do not stop for open questions: decide by judgement, apply it, and log it in
  docs/decisions.md with the exact reason.

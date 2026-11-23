# Guthi: Technical Implementation Design

> Exported from the claude.ai doc (https://claude.ai/artifact/2ouVZ5PBZWQ4zWfgUXmAX1) on 2026-11-17. Keep this file and the claude.ai doc in sync when a design decision changes.

Nov 17, 2026 · @Paarit

Guthi (formerly ExpertSwarm) is one cross-platform Python program that every computer runs; nodes find each other through a Hivemind DHT, host small expert models through Ollama, and answer each question with a team of experts chosen for it, within a deadline. This doc is the build spec: libraries, files, data shapes, ports, API, configuration, experiments and conventions. The reasons behind each rule are in **Guthi: How Every Part Works and Why**; if the two ever disagree, that doc wins.

## At a glance

*(Diagram "one node · 3 roles, shared core, 4 interfaces" is in the claude.ai doc; the text around it describes the same thing.)*

Roles sit on top of pure domain logic, and five ports connect it to the outside: Ollama for models, the DHT for status, HTTP for work, an embedder for matching questions, and a clock. Swapping the adapters behind those ports is what turns a real node into an emulated or simulated one.

## Goals, scope and design principles

**The system must show four things:**

1. It works end to end: a question goes in, a combined answer comes out.
2. A team of small experts beats one small general model on mixed questions.
3. It stays fast and accurate with network delay and peers leaving.
4. Coverage-aware placement beats random and popularity placement at scale (simulator).

**In scope (MVP):** one node program with client, host and coordinator roles; Ollama as model server; Hivemind DHT for discovery; embedding-based expert matching; deadline combining with a combiner model (synthesis, skip-if-agree, fallbacks); gap-filling placement with repair; emulated network and churn; trace-driven SimPy simulator; benchmark evaluation with baselines. **Research layer (after the MVP):** coverage-aware placement using skill profiles.

**Out of scope (MVP):** trust and verification, privacy, incentives, NAT traversal across home routers, decentralized placement, word-by-word combining, the swarm requesting missing experts, any model training.

**Design principles**

| # | Principle | What it means in code |
| --- | --- | --- |
| P1 | Runs on any OS | Pure Python; no shell commands, no OS-specific paths; CI on Ubuntu, macOS and Windows |
| P2 | Everything talks over HTTP or the DHT | No shared memory or files between nodes |
| P3 | Pluggable backends | Model server, registry, transport, embedder and clock are ports with several adapters |
| P4 | One logic, three modes | Routing, combining and placement are pure functions used unchanged by emulation, simulation and real runs |
| P5 | Deterministic experiments | Every random choice takes a seeded generator; temperature 0 for traces |
| P6 | Measure, don't assume | Each node benchmarks its own speed at startup; expert skills come from traces |
| P7 | Small and readable | Small modules, typed, documented; prefer clear code over clever code |

## Tech stack

Python 3.11 or newer, managed with **uv**. Every library below installs with pip on macOS, Windows and Linux. Ollama is the one separate install (a native app on each machine).

| Area | Library | Used for |
| --- | --- | --- |
| Language and packaging | Python 3.11+, uv, pyproject.toml (hatchling build backend) | One package, one lock file, same install everywhere |
| Model server | Ollama (external app, HTTP API on port 11434) | Runs 4-bit models with Metal (Mac), CUDA/ROCm (Linux, Windows) or CPU |
| Alternative servers | llama.cpp server, any OpenAI-compatible endpoint | Same backend interface; optional |
| DHT | hivemind | Peer discovery, storing announcements with expiry |
| DHT fallback | kademlia (pure Python, asyncio) | Used if hivemind fails to install on an OS |
| Node web service | FastAPI, uvicorn | Each node's HTTP API |
| HTTP client | httpx (async) | Calling other nodes and Ollama |
| Data models and config | pydantic v2, pydantic-settings, PyYAML | Typed schemas, validated config files |
| CLI | typer | `guthi node, ask, emulate, evaluate, simulate` |
| Hardware info | psutil | RAM and CPU of each node |
| Question matching | sentence-transformers (all-MiniLM-L6-v2, about 90 MB, runs on CPU) | Matching questions to expert types by embedding similarity |
| Optional router | IR3DE (github.com/gensyn-ai/IR3DE) | Alternative expert router to compare against |
| Simulation | simpy | Discrete-event simulation with a virtual clock |
| Data and results | numpy, pandas, pyarrow (Parquet) | Traces, logs, results |
| Benchmarks | datasets (Hugging Face) | GSM8K, MMLU, MedMCQA; human-eval later for code |
| Plots | matplotlib | Result charts |
| Logging | structlog (JSON lines) | One log format for all nodes, easy to merge |
| Testing | pytest, pytest-asyncio, hypothesis (optional) | Unit, integration and property tests |
| Quality | ruff (lint and format), mypy, pre-commit | Consistent style and type checking |
| CI | GitHub Actions matrix: ubuntu-latest, macos-latest, windows-latest | Proves OS independence on every push |

**Models (4-bit, through Ollama):** general `qwen3:1.7b` (thinking off) / `qwen3:4b-instruct` (non-thinking build; the plain `qwen3:4b` tag now always thinks, see `docs/decisions.md` D59), math `qwen2-math:1.5b`, code `qwen2.5-coder:1.5b` / `:3b`, medical `medgemma:4b` (D61), combiner `qwen3:4b` / `qwen2.5:7b`. The list and sizes live in `catalogue/experts.yaml`; the logic doc's model table is the reference. Check sizes with `ollama list` after pulling.

## Repository structure

The code is split into four layers, and **dependencies only point inward**. Anyone should be able to guess where a piece of logic lives from its name alone, and every part can be swapped or tested on its own.

| Layer | What goes here | May import | Must not import |
| --- | --- | --- | --- |
| `domain` | Pure rules and data: placement rule, expert matching, host selection, combining decisions | Only itself | Networking, Ollama, Hivemind, FastAPI, SimPy, files |
| `ports` | Interfaces to the outside world: model server, registry, transport, clock, embedder | `domain` | Any concrete technology |
| `services` | Each role's workflow: coordinator, host, client, node lifecycle | `domain`, `ports` | Concrete adapters |
| `adapters`, `api`, `cli` | Concrete technology (Ollama, Hivemind, httpx), HTTP routes, commands, and the wiring | Everything | Nothing imports them except the wiring code |

*Why:* domain logic stays pure and testable without a network, and emulation and simulation only plug in different adapters (replayed answers, an in-memory registry, a simulated clock) while the logic stays identical. `import-linter` checks these rules in CI.

```text
guthi/
├─ pyproject.toml                  # package, dependencies, ruff/mypy/pytest/import-linter config
├─ README.md
├─ CLAUDE.md                       # instructions for Claude Code
├─ catalogue/
│  ├─ experts.yaml                 # expert types, models, memory, descriptions
│  ├─ examples/                    # ~50 example questions per expert type
│  │  ├─ general.txt
│  │  ├─ math.txt
│  │  └─ ...
│  └─ skills/                      # skill profiles per type (step 12)
├─ configs/
│  ├─ node.example.yaml
│  ├─ regions.yaml                 # region delay table (emulation)
│  └─ scenarios/
│     ├─ emulation_small.yaml
│     └─ simulation_500_peers.yaml
├─ docs/
│  ├─ design/                      # how-it-works.md, technical-implementation.md
│  └─ tasks/                       # step-01-skeleton.md ... step-12-research-hooks.md
├─ src/guthi/
│  ├─ __init__.py
│  ├─ __main__.py                  # python -m guthi
│  │
│  ├─ domain/                      # pure logic, no I/O
│  │  ├─ models/
│  │  │  ├─ identifiers.py         # NodeId, ExpertTypeId, QuestionId, RegionId
│  │  │  ├─ node_profile.py        # NodeProfile, HardwareProfile, Role
│  │  │  ├─ expert_type.py         # ExpertType, ExpertVariant, ExpertRole
│  │  │  ├─ expert_announcement.py # what a host posts on the DHT
│  │  │  ├─ placement_plan.py      # PlacementPlan, Assignment
│  │  │  ├─ demand_stats.py        # what a client posts on the DHT
│  │  │  ├─ question.py            # Question
│  │  │  ├─ answer.py              # ExpertAnswer, FinalAnswer, AnswerMethod
│  │  │  ├─ trace_record.py        # one model on one benchmark question (step 8)
│  │  │  └─ skill_profile.py       # one bit per calibration question (step 12)
│  │  ├─ catalogue/
│  │  │  ├─ expert_catalogue.py    # lookup over expert types
│  │  │  └─ expert_prompt.py       # system prompt for an expert type
│  │  ├─ placement/
│  │  │  ├─ placement_policy.py    # PlacementPolicy protocol, SwarmState
│  │  │  ├─ fit_checker.py         # memory and speed check per host and variant
│  │  │  ├─ gap_filling_policy.py  # MVP rule: combiners, gaps, demand
│  │  │  ├─ random_policy.py       # baseline
│  │  │  ├─ repair_planner.py      # what to do when a host leaves
│  │  │  └─ coverage_policy.py     # research layer (stub in step 12)
│  │  ├─ routing/
│  │  │  ├─ expert_matcher.py      # similarity score per expert type
│  │  │  ├─ expert_selector.py     # ratio or gap rule, up to 3, add general
│  │  │  ├─ latency_estimator.py   # delay + (queue + 1) x answer time
│  │  │  └─ host_selector.py       # best host per expert type
│  │  ├─ combining/
│  │  │  ├─ answer_extractor.py    # final number or option from a text
│  │  │  ├─ agreement_checker.py   # do the answers agree?
│  │  │  ├─ combine_decision.py    # direct / agreed / combined / fallback / timeout
│  │  │  └─ combiner_prompt.py     # builds the combiner prompt
│  │  └─ errors.py                 # domain exceptions
│  │
│  ├─ ports/                       # interfaces (Protocols)
│  │  ├─ model_server.py           # ModelServer
│  │  ├─ registry.py               # Registry (the DHT noticeboard)
│  │  ├─ transport.py              # Transport (node-to-node calls)
│  │  ├─ embedder.py               # Embedder (text to vector)
│  │  └─ clock.py                  # Clock (real or simulated time)
│  │
│  ├─ services/                    # role workflows
│  │  ├─ node/
│  │  │  ├─ node_runtime.py        # composition root: startup, loops, shutdown
│  │  │  ├─ role_resolver.py       # which roles this node takes
│  │  │  └─ hardware_profiler.py   # memory + speed self-benchmark
│  │  ├─ coordinator/
│  │  │  ├─ coordinator_service.py # handles /join, /leave, plan publishing
│  │  │  ├─ membership_monitor.py  # detects departed hosts (silence)
│  │  │  └─ demand_tracker.py      # sums clients' demand stats
│  │  ├─ host/
│  │  │  ├─ host_service.py        # loads experts, answers /generate and /assign
│  │  │  ├─ request_queue.py       # per-expert queue + deadline drop
│  │  │  └─ heartbeat_publisher.py # posts announcements every 5 s
│  │  └─ client/
│  │     ├─ question_service.py    # the full ask flow
│  │     ├─ registry_cache.py      # local copy of announcements
│  │     └─ latency_tracker.py     # measured delay per host, penalty box
│  │
│  ├─ adapters/                    # concrete technology
│  │  ├─ model_server/
│  │  │  ├─ ollama_model_server.py
│  │  │  └─ replay_model_server.py # recorded answers (tests, simulation)
│  │  ├─ registry/
│  │  │  ├─ hivemind_registry.py
│  │  │  └─ in_memory_registry.py
│  │  ├─ transport/
│  │  │  ├─ http_transport.py
│  │  │  └─ emulated_transport.py  # adds region delay, jitter, loss
│  │  ├─ embedder/
│  │  │  └─ sentence_transformer_embedder.py
│  │  └─ clock/
│  │     ├─ system_clock.py
│  │     └─ simulated_clock.py
│  │
│  ├─ api/                         # HTTP layer (FastAPI)
│  │  ├─ app_factory.py            # builds the app for this node's roles
│  │  ├─ routes/
│  │  │  ├─ health_routes.py       # /health /profile
│  │  │  ├─ coordinator_routes.py  # /join /leave /plan
│  │  │  ├─ host_routes.py         # /generate /assign /status
│  │  │  └─ client_routes.py       # /ask
│  │  └─ schemas/                  # request and response bodies
│  │     ├─ join_schemas.py
│  │     ├─ assign_schemas.py
│  │     ├─ generate_schemas.py
│  │     └─ ask_schemas.py
│  │
│  ├─ config/
│  │  ├─ node_settings.py          # NodeSettings (pydantic)
│  │  ├─ scenario_settings.py      # ScenarioSettings
│  │  └─ settings_loader.py        # YAML + environment variables to validated settings
│  │
│  ├─ emulation/                   # many real nodes on one machine
│  │  ├─ swarm_launcher.py         # composition root
│  │  ├─ churn_controller.py
│  │  └─ hardware_emulator.py      # speed padding per virtual node, overrun log
│  │
│  ├─ simulation/                  # SimPy, large scale
│  │  ├─ simulation_engine.py      # composition root
│  │  ├─ simulated_peer.py
│  │  ├─ workload_generator.py
│  │  └─ trace_replayer.py         # expert and combiner results from traces
│  │
│  ├─ evaluation/
│  │  ├─ benchmark_loader.py
│  │  ├─ answer_scorer.py
│  │  ├─ trace_collector.py        # expert traces, matching check, combiner traces
│  │  ├─ skill_profile_builder.py  # step 12
│  │  ├─ experiment_runner.py
│  │  ├─ metrics.py
│  │  └─ result_plots.py
│  │
│  ├─ observability/
│  │  ├─ logging_setup.py          # structlog JSON lines
│  │  └─ event_names.py            # every log event name in one place
│  │
│  └─ cli/
│     ├─ main.py                   # the guthi command group
│     ├─ node_command.py           # guthi node ...
│     ├─ ask_command.py
│     ├─ emulate_command.py
│     ├─ simulate_command.py
│     ├─ evaluate_command.py
│     └─ skills_command.py
│
└─ tests/                          # mirrors src/guthi exactly
   ├─ unit/domain/routing/test_host_selector.py
   ├─ unit/domain/placement/test_gap_filling_policy.py
   ├─ integration/test_three_node_swarm.py
   └─ conftest.py
```

**Where does X live?** Ask what it is:

| If it is… | It goes in | Example |
| --- | --- | --- |
| A rule or decision | `domain/` | "pick the fastest host" → `domain/routing/host_selector.py` |
| A contract with the outside world | `ports/` | "something that runs a model" → `ports/model_server.py` |
| One role's workflow | `services/` | "the full ask flow" → `services/client/question_service.py` |
| A concrete technology | `adapters/` | "talk to Ollama" → `adapters/model_server/ollama_model_server.py` |
| An HTTP endpoint | `api/routes/` | `/join` → `api/routes/coordinator_routes.py` |
| A command | `cli/` | `guthi emulate` → `cli/emulate_command.py` |
| Wiring adapters together | the composition roots | `node_runtime.py`, `swarm_launcher.py`, `simulation_engine.py` |

## Data models

Every shape that crosses a module or network boundary is a frozen pydantic v2 model in `src/guthi/domain/models/`, one concept per file. Models posted to the DHT carry `schema_version`. IDs are `NewType`s over `str`, never bare strings.

```python
# identifiers.py
NodeId = NewType("NodeId", str)
ExpertTypeId = NewType("ExpertTypeId", str)
QuestionId = NewType("QuestionId", str)
RegionId = NewType("RegionId", str)

# node_profile.py  (DHT: nodes/<id>)
class Role(StrEnum):
    CLIENT = "client"
    HOST = "host"
    COORDINATOR = "coordinator"

class HardwareProfile(BaseModel):
    os_name: str                      # "darwin" | "windows" | "linux"
    ram_gb: float
    accelerator: str                  # "metal" | "cuda" | "rocm" | "cpu"
    model_memory_gb: float            # memory this node may use for models
    tokens_per_s: float               # self-benchmark: 64 tokens, median of 3
    benchmark_model_memory_gb: float  # size of the model used for the benchmark

class NodeProfile(BaseModel):
    schema_version: int = 1
    node_id: NodeId
    address: str                      # "http://host:port"
    region_id: RegionId
    roles: frozenset[Role]
    share: bool
    hardware: HardwareProfile

# expert_type.py  (one entry of catalogue/experts.yaml)
class ExpertRole(StrEnum):
    EXPERT = "expert"
    COMBINER = "combiner"

class ExpertVariant(BaseModel):
    ollama_model: str                 # "qwen2-math:1.5b"
    memory_gb: float

class ExpertType(BaseModel):
    expert_type_id: ExpertTypeId      # "math"
    description: str
    role: ExpertRole
    variants: list[ExpertVariant]     # smallest first
    examples_file: str | None         # required for experts; combiners have none
    avg_answer_tokens: int

# expert_announcement.py  (DHT: experts/<type>/<id>)
class ExpertAnnouncement(BaseModel):
    schema_version: int = 1
    node_id: NodeId
    address: str
    region_id: RegionId
    expert_type_id: ExpertTypeId
    ollama_model: str
    queue_length: int
    tokens_per_s: float               # measured on this model once it runs
    plan_version: int

# placement_plan.py  (DHT: plan)
class Assignment(BaseModel):
    node_id: NodeId
    expert_type_id: ExpertTypeId
    ollama_model: str

class PlacementPlan(BaseModel):
    schema_version: int = 1
    version: int
    assignments: list[Assignment]
    missing: dict[RegionId, list[ExpertTypeId]]   # types no host in the region can run

# demand_stats.py  (DHT: stats/<id>)
class DemandStats(BaseModel):
    schema_version: int = 1
    node_id: NodeId
    region_id: RegionId
    questions_per_type: dict[ExpertTypeId, int]   # last 5 minutes

# question.py
class Question(BaseModel):
    question_id: QuestionId
    text: str
    deadline_s: float = 20.0
    origin_region_id: RegionId

# answer.py
class ExpertAnswer(BaseModel):
    question_id: QuestionId
    node_id: NodeId
    expert_type_id: ExpertTypeId
    text: str
    output_tokens: int
    latency_s: float

class AnswerMethod(StrEnum):
    DIRECT = "direct"        # one answer arrived
    AGREED = "agreed"        # all answers agreed, combiner skipped
    COMBINED = "combined"    # combiner wrote the answer
    FALLBACK = "fallback"    # combiner failed; best-matching expert's answer
    TIMEOUT = "timeout"      # no answer in time, or no host available

class FinalAnswer(BaseModel):
    question_id: QuestionId
    text: str
    method: AnswerMethod
    experts_asked: list[ExpertTypeId]
    experts_answered: list[ExpertTypeId]
    latency_s: float

# trace_record.py  (Phase 2: one model on one benchmark question)
class TraceRecord(BaseModel):
    question_id: QuestionId
    benchmark: str
    expert_type_id: ExpertTypeId      # "combiner" for combiner records
    ollama_model: str
    text: str
    is_correct: bool
    prompt_tokens: int
    output_tokens: int
    compute_s: float
    combined_expert_type_ids: list[ExpertTypeId] = []   # combiner records only

# skill_profile.py  (research layer, step 12)
class SkillProfile(BaseModel):
    expert_type_id: ExpertTypeId
    question_ids: list[QuestionId]    # calibration questions, fixed order
    correct_bits: bytes               # one bit per question
```

## Ports and adapters

Five small Protocols in `src/guthi/ports/` connect the domain and services to the outside world. Real runs, emulation, simulation and tests differ only in which adapter is plugged in, and adapters are chosen only in the composition roots (`node_runtime.py`, `swarm_launcher.py`, `simulation_engine.py`).

| Port | Real node | Emulation (one machine) | Simulation and tests |
| --- | --- | --- | --- |
| ModelServer | OllamaModelServer | OllamaModelServer (one shared Ollama) + HardwareEmulator padding | ReplayModelServer (recorded answers) |
| Registry | HivemindRegistry | HivemindRegistry on localhost | InMemoryRegistry (same expiry rules) |
| Transport | HttpTransport | EmulatedTransport (region delay, jitter, loss) | SimPy timeouts in the simulator; in-process calls in tests |
| Embedder | SentenceTransformerEmbedder | SentenceTransformerEmbedder (HashingEmbedder for quick runs) | Precomputed question vectors; HashingEmbedder (bag of words, no torch) in CI |
| Clock | SystemClock | SystemClock | SimulatedClock (SimPy `env.now`); FakeClock in tests |

```python
class GenerateResult(BaseModel):
    text: str
    prompt_tokens: int
    output_tokens: int
    compute_s: float

class ModelServer(Protocol):
    async def ensure_loaded(self, ollama_model: str) -> None: ...
    async def unload(self, ollama_model: str) -> None: ...
    async def generate(self, ollama_model: str, system_prompt: str, user_prompt: str,
                       max_tokens: int) -> GenerateResult: ...
    async def loaded_models(self) -> list[str]: ...

class Registry(Protocol):
    async def start(self, bootstrap_addresses: list[str]) -> None: ...
    async def put(self, key: str, subkey: str, value: dict, ttl_s: float) -> None: ...
    async def get(self, key: str) -> dict[str, dict]: ...   # subkey -> value, unexpired only
    async def stop(self) -> None: ...

class Transport(Protocol):
    async def call(self, target_address: str, path: str, body: dict,
                   timeout_s: float) -> dict: ...

class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...

class Clock(Protocol):
    def now_s(self) -> float: ...
    async def sleep(self, seconds: float) -> None: ...
```

**OllamaModelServer** calls Ollama with httpx: `POST /api/chat` with `stream: false`, `think: false` for qwen3 models, and `options: {temperature: 0, num_predict}`. It reads `prompt_eval_count`, `eval_count`, `prompt_eval_duration` and `eval_duration`; `compute_s` is the sum of the two durations, so replay also covers reading long prompts (the combiner). Requests send `keep_alive: -1` so an assigned model stays loaded until `unload` (`keep_alive: 0`). `ensure_loaded` pulls a missing model (`POST /api/pull`) and warms it with a one-token request; `loaded_models` reads `GET /api/ps`. The node sets `OLLAMA_MAX_LOADED_MODELS` so its assigned models stay in memory.

**HivemindRegistry** wraps `hivemind.DHT`: `put` maps to `store(full_key, value, expiration_time=get_dht_time() + ttl_s, subkey=subkey)` and `get` returns the unexpired subkeys. It adds the prefix `guthi/<swarm_name>/` to every key, so test swarms on one machine never mix; all other code uses the short key names. Hivemind's calls block, so the adapter runs them through `asyncio.to_thread`.

**ReplayModelServer** returns the recorded text for (question, model) after `compute_s × speed_factor` on the Clock. It lets the whole swarm run in CI on Windows, macOS and Linux with no model installed.

**If hivemind does not install on Windows** (it has no Windows wheels): Windows runs use InMemoryRegistry for single-process tests, and `RelayRegistry` for emulation and CI with several processes. With `registry.kind: relay` the coordinator keeps an InMemoryRegistry and serves it at `POST /v1/registry/put` and `/v1/registry/get`; other nodes call it over HTTP. Same keys and expiry rules, but central, so it is never used for real multi-machine runs, which use Linux or macOS nodes. Adding a pure-Python Kademlia adapter is optional later work.

**Bootstrap addresses.** Each HivemindRegistry writes its visible multiaddresses to `data/dht_addresses.txt`; the emulation launcher reads the coordinator's file and passes it to the other nodes as `bootstrap_addresses`.

## DHT keys, heartbeats and expiry

The DHT is the shared noticeboard: nodes post their own status and read everyone else's. It never carries commands or questions; those go over direct HTTP. The names in the first column are the ones used in the logic doc and in code. In Hivemind, the part before the last `/<id>` is the key and the node id is the subkey, so reading one key lists every node under it.

| Name | Hivemind key | Subkey | Value | Written by | Refresh | Expires |
| --- | --- | --- | --- | --- | --- | --- |
| `nodes/<id>` | `nodes` | node id | NodeProfile | every node | 10 s | 30 s |
| `experts/<type>/<id>` | `experts/<type>` | node id | ExpertAnnouncement | each host, per loaded expert | 5 s | 15 s |
| `plan` | `plan` | `current` | PlacementPlan | coordinator | on change and every 30 s | 120 s |
| `stats/<id>` | `stats` | node id | DemandStats | each client | 30 s | 90 s |
| `coordinator` | `coordinator` | `current` | `{node_id, address}` | coordinator | 10 s | 30 s |
| `skills/<type>` (research layer) | `skills/<type>` | `current` | SkillProfile | coordinator | 300 s | 900 s |

The adapter adds `guthi/<swarm_name>/` in front of every key (see Ports and adapters).

**Client cache.** A background task reads `experts/<type>` for every expert type in the catalogue every 2 s into a local dictionary. Routing reads only that dictionary, so a question never waits for a DHT lookup. The catalogue lists the types, so no key scanning is needed.

**Rules**

- A node only writes its own subkey. Only the coordinator writes `plan`, `coordinator` and `skills/*`.
- Values stay small (under 4 KB).
- Readers skip entries they cannot parse and log a warning.
- Every value carries `schema_version`.

## HTTP API per role

Each node runs one FastAPI app; routers are mounted only for the roles it holds. Paths are versioned under `/v1`, bodies are pydantic models in `api/schemas/`, and errors use standard codes with `{"error": "..."}`.

| Role | Method and path | Request | Response | Purpose |
| --- | --- | --- | --- | --- |
| all | `GET /v1/health` | none | `{node_id, roles, uptime_s}` | Liveness check |
| all | `GET /v1/profile` | none | NodeProfile | Debugging |
| coordinator | `POST /v1/join` | `{node_id, address, region_id, hardware}` | `{assignment: Assignment or null}` | A host joins and gets its expert (null = stay client-only) |
| coordinator | `POST /v1/leave` | `{node_id}` | `{}` | Normal shutdown, seen at once |
| coordinator | `GET /v1/plan` | none | PlacementPlan | Debugging |
| host | `POST /v1/assign` | `{assignment, plan_version}` | `{}` | Coordinator pushes a new expert |
| host | `POST /v1/generate` | `{question_id, expert_type_id, system_prompt, user_prompt, time_budget_s}` | ExpertAnswer | Answer with one expert, or with the combiner |
| host | `GET /v1/status` | none | `{loaded_models, queue_lengths, plan_version}` | Debugging |
| client | `POST /v1/ask` | `{text, deadline_s?}` | FinalAnswer | Entry point for users, the CLI and the evaluator |

**Why `time_budget_s`, not a clock time.** Computers' clocks differ. The client sends the seconds left; the host turns it into its own local deadline when the request arrives.

**Host behaviour for `/v1/generate`**

- One asyncio queue per loaded expert: 2 workers on a GPU or Apple Silicon, 1 on CPU. `queue_length` in the announcement is this queue's length.
- When a request reaches the front: if `avg_answer_tokens ÷ tokens_per_s` would end after its local deadline, drop it with `410 Gone`.
- Expert not loaded (the plan just changed): `409 Conflict`; the client treats that host as unavailable.
- Generation stops at the model's natural end or the safety cap (about 1,024 tokens).
- The combiner is called through the same endpoint with `expert_type_id: combiner`; the client builds the combiner prompt.

**`/v1/assign`** replies `{}` at once and loads in the background (a pull can take minutes): it loads the new model first, starts announcing it, then unloads the old one (make-before-break). Plans older than the host's current version are ignored.

## Node lifecycle and roles

**Startup sequence (`services/node/node_runtime.py`)**

1. Load and validate settings (YAML, then `GUTHI_` environment overrides) and the catalogue. Fail fast with a clear message.
2. Profile the hardware: RAM with psutil; accelerator from Ollama. Memory for models: 50% of RAM on Apple Silicon, 90% of GPU memory on NVIDIA or AMD, 40% of RAM on CPU-only machines.
3. If `share` is true: self-benchmark with the smallest catalogue expert (64 tokens, median of 3 runs).
4. Embed every expert type's example questions and average them into expert vectors. Cache them in `data/cache/`, keyed by a hash of the catalogue.
5. Resolve roles (table below).
6. Start the registry with the bootstrap addresses, then the FastAPI server.
7. Start the background loops: profile heartbeat every 10 s; host announcements every 5 s and plan check every 15 s; client cache every 2 s and stats every 30 s; coordinator entry every 10 s, membership check every 10 s and plan re-post every 30 s.
8. If a host: `POST /v1/join`, load the assigned model, start announcing it.

**On shutdown** (Ctrl+C, or SIGTERM where available): stop accepting work, call `POST /v1/leave` (best effort), stop the loops, leave the DHT. Entries then expire by themselves.

| Role | Rule |
| --- | --- |
| Client | Always on |
| Host | `share: true` and at least one expert variant passes the fit check (memory and speed; see Placement). The coordinator makes the final call on `/v1/join`. |
| Coordinator | Started with `--coordinator` (the bootstrap node). One coordinator in the MVP; no automatic takeover. |

`node_runtime.py` is a composition root inside `services/`, so import-linter has one exception: it alone may import `adapters` and `api`. Key names and refresh/expiry times live in `domain/registry_keys.py`. Step 5 already runs the host announcement (5 s), coordinator entry (10 s) and client cache (2 s) loops, since a node is unusable without them; step 6 adds the rest. The `hardware` settings can replace measured memory and speed (tests, emulation), and the client caps the combiner reserve at half the deadline for very short deadlines.

The settings can force roles (`roles: [client]`) for experiments. Sharing is never turned on automatically: the owner decides whether to share; the system decides what to host.

**Host plan check.** Every 15 s a host reads `plan`. If it is newer and lists a different assignment for this node, the host applies it make-before-break. This is the safety net for a failed `/v1/assign`.

**Coordinator.** In the MVP there is no periodic global replan. The coordinator acts on three events: a `/v1/join` (GapFillingPolicy), a departure seen through `/v1/leave` or a missing `nodes` entry (RepairPlanner), and a change in which expert types a region can run (it updates `plan.missing`).

## Routing on the client

The rules live in `domain/routing/`; the reasons are in the logic doc (Life of a question, steps 1 to 4).

1. **Match** (`expert_matcher.py`): the Embedder turns the question into a vector; cosine similarity against every expert vector gives a score per expert type. The combiner type is never matched.
2. **Select** (`expert_selector.py`): the selection rule is a setting. `ratio` (default): keep types scoring at least `selection_ratio × best` (0.8). `gap`: keep types scoring at least `best − selection_gap` (0.05). Either way, keep at most 3, and add general if fewer than 2 remain. The default rule and value are fixed in step 8 from the score distribution on the calibration set, because MiniLM scores often sit in a narrow band where a pure ratio keeps 3 types too often.
3. **Estimate** (`latency_estimator.py`): `network delay + (queue_length + 1) × avg_answer_tokens ÷ tokens_per_s`. The client measures delay (running average of its own request times); hosts report queue and speed; the catalogue gives average answer length.
4. **Choose hosts** (`host_selector.py`): for each type, the host with the lowest estimate. Skip hosts whose estimate exceeds the expert time budget (`deadline_s − combiner_reserve_s`, 20 − 6 = 14 s by default) and hosts in the 30 s penalty box. Hosts in other regions are allowed; their delay is part of the estimate.
5. **Missing type**: if no host of a selected type fits the budget anywhere, drop that type. If fewer than 2 types remain, add the next best-scoring type that has a host in budget (general first). If none can be reached, return `timeout` with the text "No expert available right now".
6. **Retry**: if a call fails (for example the host just left and its announcement has not expired yet), ask the next-best host of the same type once, if one can still answer in the remaining time. The same applies to the combiner. See `docs/decisions.md` D31.

**Accuracy routing (Avengers-style, `routing.method: accuracy`).** Instead of steps 1 and 2,
the question goes to its nearest topic cluster and the client asks hosts running the
`team_size` most accurate models for that cluster, measured on the calibration traces
(`catalogue/routing/profile.json`, built by `guthi evaluate traces` and copied there by
`guthi skills build`). See `docs/decisions.md` D69 to D71 and `docs/plan-avengers-adoption.md`.

## Combining on the client

The rules live in `domain/combining/`; the reasons and the exact combiner prompt are in the logic doc (Combining).

| Situation | Result | Method |
| --- | --- | --- |
| No answer by the end of the expert time | "No answer in time" | `timeout` |
| Exactly one answer | That answer | `direct` |
| All answers agree | The best-matching expert's answer; combiner skipped | `agreed` |
| Answers disagree | Question and answers go to the nearest, least busy combiner (chosen like a host, with the combiner reserve as its budget), which writes the final answer | `combined` |
| Combiner fails or is too slow | The answer of the expert with the highest match score | `fallback` |

**Agreement** (`agreement_checker.py`): two answers agree if their extracted final values are equal; for answers with no extractable value, if their embedding similarity is above 0.9. All pairs must agree.

**Answer extraction** (`domain/combining/answer_extractor.py`), shared by agreement and by benchmark scoring in `evaluation/answer_scorer.py`:

| Answer kind | Rule |
| --- | --- |
| Number | The number after "Answer:", "####" or "answer is"; otherwise the last number in the text. Commas and currency are removed; compared as a decimal. |
| Option | The letter after "Answer:"; otherwise the last standalone A to D. |
| Free text | No value; agreement uses embedding similarity. |

The fallbacks (last number, last standalone A to D) apply only when the answer kind is known, as in benchmark scoring. For agreement between experts the kind is unknown, so only a value after a marker counts; otherwise almost every free-text answer would yield some number. Experts are prompted to end with `Answer: <value>`, so short answers still compare by value.

**Expert prompt** (`domain/catalogue/expert_prompt.py`), the same for every type: *"You are an assistant specialised in {description}. Answer the question clearly and correctly. If it asks for a number or an option, end with 'Answer: \<value>'."* The user prompt is the question (with the options for multiple choice).

**Combiner prompt** (`domain/combining/combiner_prompt.py`): exactly the text in the logic doc.

## Placement and repair on the coordinator

The rules live in `domain/placement/`. Every policy has the same interface, so an experiment switches policy with one setting.

```python
@dataclass(frozen=True)
class SwarmState:
    plan: PlacementPlan
    live_hosts: list[NodeProfile]
    demand: dict[tuple[RegionId, ExpertTypeId], int]          # last hour
    region_delays_ms: dict[tuple[RegionId, RegionId], float]
    skill_profiles: dict[ExpertTypeId, SkillProfile] | None = None   # research layer
    reliability: dict[NodeId, float] | None = None                   # research layer

class PlacementPolicy(Protocol):
    name: str
    def assign_joining_host(self, host: NodeProfile, swarm: SwarmState) -> Assignment | None: ...
    def rebalance(self, swarm: SwarmState) -> list[Assignment]: ...   # MVP policies return []
```

**Fit check** (`fit_checker.py`), used by every policy and by repair. A variant fits a host when both hold:

- **Memory:** `variant.memory_gb ≤` the host's free model memory.
- **Speed:** estimated answer time `≤` the budget. Estimated speed = `tokens_per_s × benchmark_model_memory_gb ÷ variant.memory_gb` (a rough rule: bigger models are slower in proportion to size; replaced by the measured speed once the host runs the model). Answer time = `avg_answer_tokens ÷ estimated speed`. The budget is the expert time budget (14 s) for experts and the combiner reserve (6 s) for combiners.

A host for which nothing fits stays client-only: `/v1/join` returns no assignment. This stops placement from giving slow CPU laptops experts that routing would always skip.

**GapFillingPolicy** (`gap_filling_policy.py`, the MVP rule and main baseline), for a joining host in region r:

1. Combiners first: fewer than 2 combiners in the swarm and one fits → combiner.
2. Fill gaps: the first expert type missing in region r, in catalogue order, that fits.
3. Add copies: for each type that fits, `demand(r, type) ÷ (copies in r + 1)`; pick the highest.
4. Size: the largest variant of the chosen type that fits.

**Types that fit nowhere in a region.** If no live host in region r can run a type (for example the 3.3 GB medical model in a region of small laptops), the coordinator lists it in `plan.missing[r]`. Gap filling skips it there, and clients reach a copy in the nearest region through the normal estimate. Experiments report the share of questions affected.

**RepairPlanner** (`repair_planner.py`): when a host departs, act only if it held the only copy of a type in its region. Pick a replacement in that region that fits, preferring a host with free memory, then a host whose current type has another copy in the region. If none, use the nearest region by the delay table. Send `POST /v1/assign` and update the plan. If no host anywhere fits, add the type to `plan.missing`.

**One expert per host.** `/v1/assign` replaces a host's model (make-before-break), so placement and repair treat each host as running one model: a joining host has its full model memory free, and "a host with free memory" in repair means a live host with no assignment. `missing_type_finder.py` computes `plan.missing`: per region with live hosts, the expert types no host there runs or could run.

**RandomPolicy** (`random_policy.py`, baseline): a random type that fits, from the seeded generator.

**CoveragePolicy** (`coverage_policy.py`, research layer; a stub until after step 12). It maximises reachable coverage: for users in each region, weighted by demand, the chance that at least one expert they can reach in time, on a node that is online, answers correctly.

```latex
RC(P) = \sum_{r} w_r \cdot \frac{1}{|Q|} \sum_{q \in Q} \Big[ 1 - \prod_{(n,t) \in R_P(r)} \big(1 - a_n \cdot c_t(q)\big) \Big]
```

- `w_r`: share of demand from region r. `Q`: calibration questions.
- `R_P(r)`: (node, type) pairs in plan P that a user in region r can reach within the expert time budget.
- `a_n`: node n's reliability (share of time online). `c_t(q)`: 1 if type t answered q correctly (its skill profile), else 0.

Greedy: repeatedly add the (node, type) pair with the best coverage gain per GB of memory until nothing fits or no pair gains, keeping the two-combiner rule. A new plan replaces the current one only if RC improves by at least 1 point, and at most 20% of nodes change per round. If RC is monotone and submodular, greedy has a (1 − 1/e) guarantee; the deadline cut-off may break that, which the thesis must check. For large simulations, compute RC with numpy bit arrays over the calibration questions.

## Network emulation, hardware speed and churn

All of this is our own Python code, so it works the same on macOS, Windows and Linux; no tc or netem.

**Region delay table (`configs/regions.yaml`).** Round-trip times below; one-way delay is half. These are starting assumptions, to be replaced by real ping measurements when available.

| From \\ To | ktm | pkr | del | fra |
| --- | --- | --- | --- | --- |
| ktm (Kathmandu) | 5 ms | 20 ms | 50 ms | 180 ms |
| pkr (Pokhara) | 20 ms | 5 ms | 60 ms | 190 ms |
| del (Delhi) | 50 ms | 60 ms | 5 ms | 140 ms |
| fra (Frankfurt) | 180 ms | 190 ms | 140 ms | 5 ms |

**EmulatedTransport** wraps HttpTransport: it waits one-way delay plus jitter before sending and again before returning. Jitter is normal with a standard deviation of 10% of the delay; an optional `loss_rate` makes a call time out. Answers are short text, so bandwidth is ignored.

**Hardware speed (`emulation/hardware_emulator.py`).** Each virtual node has a hardware class (`configs/hardware_classes.yaml`). A host pads its reply so the total time is `compute_s × speed_factor`, where `compute_s` is the model server's own measure of the work: Ollama's prompt and answer durations (which exclude time spent waiting for the shared Ollama), or the trace's `compute_s` with recorded answers. Real time above the target (with 5% plus 0.1 s tolerance for HTTP overhead) is an overrun.

**Fastest class at real speed.** Padding can only slow a node down, so the launcher divides every class's speed factor by the scenario's fastest factor: the fastest class runs at this machine's real speed and every other class keeps its speed ratio to it (with the table below, in a scenario with gpu_24, a mac_16 node runs 2.5 times slower than this Mac). Each node's `tokens_per_s` for the fit check is set the same way from this machine's measured speed on the smallest expert (or `reference_tokens_per_s` with recorded answers), so placement and timing agree.

| Class | Example | Memory for models | speed\_factor |
| --- | --- | --- | --- |
| cpu\_laptop | old laptop, CPU only | 3 GB | 4.0 |
| mac\_16 | Apple Silicon, 16 GB | 8 GB | 1.0 (reference) |
| gpu\_12 | desktop, 12 GB GPU | 10 GB | 0.6 |
| gpu\_24 | desktop, 24 GB GPU | 20 GB | 0.4 |

The speed factors are placeholders; calibrate them on real machines when possible. With these values a cpu\_laptop fails the fit check for most experts and stays client-only, and medical (3.3 GB) never fits it; both are expected and are reported.

**Known limitation: one shared Ollama.** All virtual nodes call the same Ollama, so under load they slow each other down, and padding can only add delay, never remove it. Emulated timings are therefore pessimistic under load. Mitigations:

- Set `OLLAMA_NUM_PARALLEL=1`, so requests queue instead of slowing each other unpredictably.
- The hardware emulator logs an **overrun** whenever the real time already exceeds the padded target.
- Keep the workload rate low enough that overruns stay under 5% of requests; runs above that are flagged and not used for simulator validation.
- If 2 or 3 physical machines are available (lab or friends), repeat one small scenario on them as an extra check.

The thesis states this limitation.

**Departures.** The coordinator logs each departure with a reason: `leave` (the node called `/v1/leave`) or `silent` (its profile expired; MembershipMonitor checks every 10 s and gives newly joined hosts a 10 s grace period). A killed host is detected within about 40 s (37 s measured on localhost with Hivemind).

**Churn (`emulation/churn_controller.py`, same model in the simulator).** Each node alternates between online and offline periods drawn from exponential distributions (for example a mean of 20 minutes online and 5 offline). Churn is reported as the average share of nodes offline (0, 10, 20, 40%). Leaving is abrupt: the process is killed without a goodbye. The coordinator can be excluded from churn. All draws use the scenario seed.

## Benchmarks, traces and skill profiles

Step 8 records every model's answer to every benchmark question once. The traces give the accuracy results, the data to calibrate the selection rule, real combiner results, and the replay data for the simulator.

**Question sets (`evaluation/benchmark_loader.py`)**

| Set | Expert type it targets | Answer kind | Calibration | Test |
| --- | --- | --- | --- | --- |
| GSM8K | math | number | 100 from train | 300 from test |
| MMLU general subjects | general | option | 100 from dev/validation | 300 from test |
| MedMCQA + MMLU medical subjects | medical | option | 100 from validation | 300 from test |
| Code (later) | code | code | small held-out part | the rest |

That is 1,200 questions in total. MedMCQA publishes no test answers, so its validation split is divided in two by question id for calibration and test (`docs/decisions.md` D43); `guthi evaluate questions` samples and saves the questions without any model. Calibration and test never overlap; each question gets a stable id (hash of benchmark name and original id); sampling uses a fixed seed. The sizes are settings and can be raised if the machine copes.

**Procedure (`evaluation/trace_collector.py`), resumable, one request at a time**

1. **Expert traces.** Every model variant in the catalogue (general 1.7b and 4b, math, code 1.5b and 3b, medical) on every question, with the expert prompt, temperature 0 and the safety cap. One file per model: `data/traces/<model>.parquet`.
2. **Matching check.** Embed every calibration question and store its score per expert type. The report shows the score distribution and how many types each selection rule (`ratio`, `gap`) keeps, and step 8 fixes the default rule from it.
3. **Combiner traces.** For each question, take the types the chosen selection rule picks (with general added if needed). For every set of 2 or 3 of them whose recorded answers disagree, run the combiner (both variants) on those answers and store a TraceRecord with `expert_type_id: combiner` and the combined types. The default expert variants are used, to bound the cost.
4. **Report (`data/reports/traces.md`):** accuracy per model per set; best single general model vs best routed expert vs team with the **real** combiner vs "at least one expert right" (the oracle), plus the gap between the real combiner and the oracle.

**Rough cost:** about 7,200 expert runs plus the combiner runs on disagreeing sets. At a few seconds each on a Mac, that is one to two days of unattended running. If short of time, run the combiner on the test set first.

**Skill profiles (step 12, research layer).** For each expert type, one bit per calibration question (300 questions, about 38 bytes), from its default variant's traces. Helpers compute accuracy, overlap between two types, and coverage of a set of types.

## Emulation launcher and simulator

### Emulation (`emulation/swarm_launcher.py`): real nodes on one machine

1. Read the scenario file (nodes, regions, hardware classes, churn, workload, seed, duration).
2. Check that Ollama is running and the catalogue models are pulled; pull missing ones.
3. Start the coordinator as a child process (`subprocess` with `sys.executable`, so it works on every OS) and wait until `/v1/health` answers.
4. Start the other nodes with free ports, their region, hardware class and the bootstrap address.
5. Wait until every host has its assignment and announces it.
6. Start churn and the workload (questions sent to client nodes at the scenario's rate).
7. At the end, stop everything and merge every node's JSON log into `data/runs/<run_id>/` with the scenario file and the git commit hash.

The run folder holds `scenario.yaml`, `nodes/<n>/` (config and log per node), `events.jsonl` (all logs merged by time), `results.jsonl` (one line per question), `churn.jsonl` and `summary.json` (answers by method, latency, departures by reason, repairs and the overrun share). Scenarios can also set `registry_kind` (hivemind or relay), `model_server` (ollama or replay), `embedder`, `network` (jitter, loss) and the paths of the region, hardware-class and catalogue files. `configs/scenarios/emulation_ci.yaml` is a 2-minute run with recorded answers, the hashing embedder and the relay registry, run by CI on every OS (`pytest -m emulation`); `pytest -m dht` runs the Hivemind tests on Linux and macOS.

### Simulation (`simulation/simulation_engine.py`): hundreds of peers in virtual time

SimPy runs a virtual clock. Peers, the coordinator, churn and the workload are SimPy processes. No model runs: answers, correctness and compute times are replayed from the traces.

```python
env = simpy.Environment()
for peer in scenario.peers:
    env.process(peer_lifecycle(env, peer))     # join, heartbeats, online/offline cycles
    env.process(host_worker(env, peer))        # queue + replayed compute time
env.process(coordinator_process(env))          # same GapFillingPolicy and RepairPlanner
env.process(workload(env, scenario))           # questions per region at a rate
env.run(until=scenario.duration_s)
```

- **Same logic:** the workload uses the same ExpertMatcher (with precomputed question vectors), ExpertSelector, HostSelector, agreement checker and combine decision; the coordinator uses the same placement policy and repair planner. Only the clock, the registry and the network differ.
- **Registry:** InMemoryRegistry with the same expiry rules, so an offline peer disappears from routing after the same 15 s.
- **Compute time** = trace `compute_s × speed_factor`, plus queueing.
- **Combiner outcome:** replay the recorded combiner result for that question and that set of answered types. If none exists, count the combined answer as correct when any expert answer was correct, and mark that question's `combiner_outcome_source` as `assumed` (otherwise `recorded`). Results always report the share of assumed outcomes, and accuracy both with and without them.
- **Scale target:** 500 to 1,000 peers, 1 to 2 simulated hours, finishing in minutes on a laptop.
- **Measured:** 500 peers for 1 simulated hour run in about 25 s on an Apple Silicon laptop. Simplifications (shared heartbeat moments, one shared client cache, no jitter, 10 s model load) and the speed option for validation are listed in `docs/decisions.md` D49 to D55; `guthi simulate sweep` runs E3 to E6 with B2 to B4 at 50, 200 and 500 peers (D56, D57).
- **Validation (step 11):** run the small emulation scenario in the simulator too and compare accuracy and latency distributions within a tolerance stated in the report. Only emulation runs with overruns under 5% are used.

## Configuration and CLI

All settings are YAML files validated by pydantic-settings at startup. Environment variables with the prefix `GUTHI_` override any field (for example `GUTHI_PORT=8101`; nested fields use `__`, as in `GUTHI_ROUTING__DEADLINE_S=30`).

**One real node (`configs/node.example.yaml`)**

```yaml
swarm_name: guthi-dev
node_id: auto                 # created and stored on first run
region_id: ktm
listen_host: 127.0.0.1        # address the HTTP API binds to and announces
port: 8100
data_directory: data          # node id file and expert vector cache
share: true                   # the owner allows hosting
coordinator: false            # true on the bootstrap node
roles: auto                   # or a list, e.g. [client]
bootstrap_addresses: []       # e.g. ["/ip4/192.168.1.10/tcp/31337/p2p/QmBootstrapPeerId"]
regions_file: null            # round-trip times between regions, e.g. configs/regions.yaml
dht:
  listen_addresses: ["/ip4/0.0.0.0/tcp/0"]   # this node's DHT peer; addresses go to data/dht_addresses.txt
hardware:                     # leave null to measure; set to override (tests, emulation)
  accelerator: auto           # auto | metal | cuda | rocm | cpu
  gpu_memory_gb: null         # needed for cuda / rocm
  model_memory_gb: null
  tokens_per_s: null          # set to skip the self-benchmark
  benchmark_model_memory_gb: null
embedder:
  kind: sentence_transformer  # sentence_transformer | hashing (no torch; tests, CI)
  model_name: all-MiniLM-L6-v2
model_server:
  kind: ollama                # ollama | replay
  url: http://127.0.0.1:11434
  max_loaded_models: 2
  replay_file: null            # recorded answers for kind: replay
registry:
  kind: hivemind              # hivemind | in_memory (one process) | relay (no Hivemind, e.g. Windows)
  relay_address: null         # the coordinator's address, for kind relay
routing:
  deadline_s: 20
  combiner_reserve_s: 6
  max_expert_types: 3
  selection_rule: ratio       # ratio | gap (default fixed in step 8)
  selection_ratio: 0.8
  selection_gap: 0.05
  agreement_similarity: 0.9
  penalty_box_s: 30
host:
  safety_cap_tokens: 1024
placement:
  policy: gap_filling         # gap_filling | random | coverage (research layer)
  combiners_required: 2
  demand_window_s: 3600
logging:
  directory: data/logs
  level: INFO
emulation: null               # set by guthi emulate for virtual nodes
```

**An emulation scenario (`configs/scenarios/emulation_small.yaml`)**

```yaml
mode: emulate
seed: 42
duration_s: 1800
nodes:
  - {count: 1, region_id: ktm, hardware: mac_16, coordinator: true, churn: false}
  - {count: 2, region_id: ktm, hardware: cpu_laptop}
  - {count: 2, region_id: pkr, hardware: mac_16}
  - {count: 2, region_id: del, hardware: gpu_12}
  - {count: 1, region_id: fra, hardware: gpu_24}
churn: {mean_online_s: 1200, mean_offline_s: 300}
workload:
  rate_per_s: 0.2
  question_source: catalogue_examples   # or benchmark_test (Phase 2)
  region_mix: {ktm: 0.5, pkr: 0.3, del: 0.2}
placement: {policy: gap_filling}
```

A simulation scenario uses the same format with `mode: simulate` and counts in the hundreds.

**CLI (`guthi ...`, built with typer)**

| Command | What it does |
| --- | --- |
| `guthi node --config configs/node.yaml [--coordinator] [--bootstrap ADDR] [--region R] [--share yes\|no]` | Run one real node |
| `guthi ask "question" --node http://127.0.0.1:8100` | Ask a running swarm one question |
| `guthi emulate configs/scenarios/emulation_small.yaml` | Start a virtual swarm on this machine and run the workload |
| `guthi evaluate traces` | Record every model on every benchmark question (resumable), then combiner traces |
| `guthi evaluate report` | Accuracy, matching check and the real-vs-oracle combiner report |
| `guthi evaluate run <scenario>` | Run one experiment with 3 seeds and save results |
| `guthi evaluate plot <run_id>` | Draw the result charts |
| `guthi simulate configs/scenarios/simulation_500_peers.yaml` | Run the SimPy simulator |
| `guthi skills build` | Build skill profiles from traces (step 12) |

## Evaluation

**Metrics, logged per question into `results.parquet`**

| Metric | Definition |
| --- | --- |
| Accuracy | Share of questions whose final answer is correct |
| Latency | Time from `/v1/ask` to the final answer: median, 95th and 99th percentile |
| Timeouts | Share of questions with no answer in time or no expert available |
| Experts asked / answered | Average number of types asked and how many replied |
| Method mix | Share of `direct`, `agreed`, `combined`, `fallback`, `timeout` |
| Missing-type share | Share of questions where a selected type had no host within budget |
| Compute cost | Output tokens across all experts and the combiner per question |
| Combiner outcome source | Simulation only: share of recorded vs assumed combiner results |
| Overruns | Emulation only: share of requests where real time exceeded the padded target |
| Plan changes | Assignments changed per hour |
| Reachable coverage | Research layer: RC of the active plan, sampled every minute |

**Baselines**

| Baseline | How it is run |
| --- | --- |
| B1: one general small model, local | Trace replay of the best general model, no network |
| B2: route to one expert (Gensyn-style) | Same swarm, `max_expert_types: 1`, no combiner |
| B3: random placement | Same swarm, `placement.policy: random` |
| B4: centralized team | All experts and the combiner on one machine, no network delay |
| B5: Petals running a 70B model | Reference values only: latency from our earlier floor model (about 170 s for 500 tokens at 40 ms per hop), accuracy from published 70B results, clearly labelled |

**Experiments**

| # | Question | Varies | Mode |
| --- | --- | --- | --- |
| E1 | Does a team beat one small model? | B1 vs best routed expert vs team with the real combiner vs oracle | Traces only |
| E2 | Does it work end to end? | Small swarm, no churn | Emulation |
| E3 | How do deadline and delay trade off with accuracy? | Deadline 10, 20, 30 s; delay table ×1 and ×3 | Emulation + simulation |
| E4 | How robust is it to churn? | 0, 10, 20, 40% offline | Emulation + simulation |
| E5 | Does placement matter at scale? | Random vs gap filling (then coverage-aware); 50 to 1,000 peers | Simulation |
| E6 | Are small variants on weak nodes worth it? | With and without the 1.5B/1.7B variants | Simulation |
| E7 | Does the simulator match reality? | Same scenario in both | Emulation vs simulation |

Each configuration runs with at least 3 seeds; results report the mean and spread. Charts: accuracy vs latency per configuration, latency distributions, accuracy vs churn, accuracy vs swarm size.

## Code conventions

The aim: a name tells you what something is and where it lives, every file has one job, and the rules are checked by tools rather than memory.

### Naming

| Thing | Rule | Examples |
| --- | --- | --- |
| Packages | Lowercase, one concept | `routing`, `placement`, `combining` |
| Modules (files) | snake\_case, named after the one main thing inside | `host_selector.py` contains `HostSelector` |
| Classes | PascalCase nouns | `PlacementPlan`, `ExpertAnnouncement` |
| Services | End with `Service` | `CoordinatorService`, `QuestionService` |
| Ports (interfaces) | Named by capability, no technology name | `ModelServer`, `Registry`, `Embedder` |
| Adapters | Technology + port name | `OllamaModelServer`, `HivemindRegistry` |
| Policies | End with `Policy` | `GapFillingPolicy`, `RandomPolicy` |
| API bodies | End with `Request` or `Response` | `JoinRequest`, `AskResponse` |
| Functions and methods | Start with a verb | `select_hosts()`, `estimate_latency_s()`, `publish_plan()` |
| Booleans | `is_`, `has_`, `should_`, `can_` | `is_host`, `should_skip_combiner` |
| Units | Always a unit suffix | `deadline_s`, `delay_ms`, `memory_gb`, `answer_tokens` |
| Constants | UPPER\_SNAKE, in the package that owns them | `MAX_EXPERTS_PER_QUESTION = 3` |
| Identifiers | Typed with `NewType`, never a bare `str` | `NodeId`, `ExpertTypeId` |
| Private helpers | Leading underscore | `_score_host()` |
| Log events | Lowercase, dotted: area.object.action | `host.request.dropped`, `coordinator.host.departed` |
| Tests | `test_<behaviour>_when_<condition>` | `test_drops_request_when_deadline_cannot_be_met` |

No abbreviations except widely known ones (`id`, `dht`, `http`, `api`, `rtt`): `estimated_latency_s`, not `est_lat`.

### File and code rules

1. **One main concept per file**, aiming for under about 300 lines; split a file when it does two jobs.
2. **Every module starts with a docstring** stating its single responsibility in one or two sentences.
3. **`__init__.py` only re-exports** the package's public names; no logic in it.
4. **Domain code is synchronous and pure:** inputs in, decisions out. Time comes from a `Clock`, randomness from a seeded `numpy.random.Generator` passed in; no I/O.
5. **Services and adapters are async.** Blocking calls (Hivemind, embeddings, large file writes) go through `asyncio.to_thread`. One shared `httpx.AsyncClient` per node; every network call has a timeout derived from the deadline.
6. **Dependency injection through constructors.** No global singletons. Adapters are chosen in exactly three composition roots: `node_runtime.py` (real node), `swarm_launcher.py` (emulation), `simulation_engine.py` (simulation).
7. **Configuration only through pydantic settings.** No hard-coded paths, ports or numbers in logic; every default lives in a settings class with a comment explaining it. Environment variables with the prefix `GUTHI_` override fields.
8. **Errors:** domain exceptions live in `domain/errors.py` (`NoHostAvailableError`, `DeadlineExceededError`, `ExpertNotLoadedError`, `ModelServerError`, and `TransportError` with the status code when the node replied). Adapters catch technology errors (httpx, Hivemind, Ollama) and re-raise domain errors, so services never handle a library exception directly. Background loops log and continue; one failed heartbeat never stops a node.
9. **Logging:** structlog JSON lines with `ts`, `node_id`, `event` and the relevant ids (`question_id`, `expert_type_id`, `plan_version`). Event names come from `observability/event_names.py`. No `print` outside the CLI.
10. **Types everywhere;** `mypy --strict` on `domain/` and `ports/`, normal mode elsewhere. Use `X | None` and built-in generics.

### Example of one file

```python
"""Choose the fastest reachable host for each selected expert type."""

from dataclasses import dataclass

from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.identifiers import ExpertTypeId, NodeId
from guthi.domain.routing.latency_estimator import LatencyEstimator


@dataclass(frozen=True)
class HostChoice:
    """The host chosen for one expert type and its estimated answer time."""

    expert_type_id: ExpertTypeId
    node_id: NodeId
    estimated_latency_s: float


class HostSelector:
    """Picks, for each expert type, the host expected to answer soonest."""

    def __init__(self, latency_estimator: LatencyEstimator) -> None:
        self._latency_estimator = latency_estimator

    def select_hosts(
        self,
        expert_type_ids: list[ExpertTypeId],
        announcements: list[ExpertAnnouncement],
        time_budget_s: float,
        excluded_node_ids: set[NodeId],
    ) -> list[HostChoice]:
        """Return one host per expert type that can answer within the time budget.

        Expert types with no reachable host are left out of the result.
        """
        ...
```

### Cross-platform rules

- Paths with `pathlib.Path` only; data directories come from settings, never hard-coded.
- Child processes with `subprocess` and `sys.executable`, never shell strings.
- No OS-specific tools (tc, netem, bash) in the main code path; optional Linux helpers live in `scripts/linux/` and are never required.
- Text files UTF-8; line endings normalized by `.gitattributes`.
- Ports configurable; the emulation launcher finds free ports itself.

### Testing

| Level | What | Tools |
| --- | --- | --- |
| Unit | Domain logic: matching, selection, latency estimate, placement rule, repair, agreement, combine decision | pytest, hypothesis for property tests |
| Integration | A 3-node swarm with `ReplayModelServer` and `InMemoryRegistry`, then with `HivemindRegistry` on localhost | pytest-asyncio |
| Simulation | The same small scenario gives the same metrics on repeated runs with the same seed | pytest |
| Cross-platform | All of the above on Ubuntu, macOS and Windows | GitHub Actions |

- `tests/` mirrors `src/guthi/` file for file.
- Target at least 80% line coverage on `domain/`.
- Tests that need a real Ollama are marked `@pytest.mark.ollama` and skipped in CI.

### Tooling that enforces the rules

| Tool | Enforces |
| --- | --- |
| `ruff format`, `ruff check` (rules E, F, I, UP, B, SIM, ASYNC; line length 100) | Style, import order, common bugs |
| `mypy` | Types (strict in `domain/` and `ports/`) |
| `import-linter` | The layer rules: `domain` imports nothing outside itself; `services` never import `adapters` |
| `pytest` + coverage | Tests and the coverage target |
| `pre-commit` | Runs all of the above before each commit |
| GitHub Actions | The same on all three operating systems |

### Git

- `main` always passes CI; work happens on short branches (`feat/host-selector`) merged by pull request.
- Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`.
- Every experiment run records the git commit hash and the full scenario file in its run folder, so results can be reproduced.

## Build order and definition of done

The build order is the 12 steps in **Guthi: Implementation Phases and Claude Code Tasks**: Phase 1 (steps 1 to 7) builds a working swarm on one machine; Phase 2 (steps 8 to 12) produces the measured results, the simulator and the research-layer hooks. Each step has its own task file with acceptance checks.

**Definition of done for any task:** code typed and documented, unit tests added, ruff and mypy clean, CI green on all three operating systems, and any new setting documented in the example configs.

**Open decisions**

- Confirm the Mac's chip and RAM, to fix model sizes and `max_loaded_models`.
- Check that the name `guthi` is free on PyPI and GitHub before step 1.
- Check that hivemind installs with Python 3.11 on each OS; on Windows, fall back as described in Ports and adapters.
- Fix the default selection rule (`ratio` or `gap`) and its value from the step 8 matching check.
- Replace the placeholder delays and speed factors with real measurements when machines are available; try one validation run on 2 or 3 physical machines.
- Decide whether to compare against IR3DE's router as an extra routing baseline.
- Research layer: check whether reachable coverage keeps the greedy guarantee once the deadline cut-off is included.

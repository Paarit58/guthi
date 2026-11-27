# Commands: running Guthi, in order

Steps 1 to 4 are done once. Step 5 runs the real swarm on one Mac; step 6 runs experiments
without starting nodes by hand.

## 1. Setup (once)

```bash
# Tools: uv and Ollama
brew install uv
brew install ollama        # or the Ollama app from ollama.com

# The project with all extras (DHT, embeddings, simulator, dev tools)
cd ~/Documents/Masters/Thesis/Guthi
uv sync --all-extras

# The pool models (about 13 GB together)
ollama pull qwen3:1.7b
ollama pull qwen3:4b-instruct
ollama pull qwen2.5:7b
ollama pull qwen2-math:1.5b
ollama pull medgemma:4b
ollama pull qwen3:14b        # only for the reference traces
```

## 2. Checks (optional)

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run lint-imports
```

## 3. Profiling (the overnight run; done on 2026-11-23 and 24)

```bash
uv run guthi evaluate questions                          # sample the 1,000 questions
uv run guthi evaluate traces --models qwen3:4b-instruct  # one batch per model (repeat --models)
uv run guthi evaluate traces --finish                    # profile, teams, combiner runs, report
```

Before a long run: close heavy apps, keep the Mac plugged in, start Ollama with
`OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve`,
and prefix each batch with `caffeinate -i -s`.

## 4. Ship the routing profile with the catalogue

```bash
uv run guthi skills build
```

This writes `catalogue/routing/profile.json`. Real nodes need it for accuracy routing (D69) and
team-coverage placement (D74); without it they fall back to similarity routing and gap filling.

## 5. The real swarm on one Mac (one terminal per node)

**Terminal 1: Ollama**

```bash
OLLAMA_NUM_PARALLEL=2 OLLAMA_MAX_LOADED_MODELS=4 ollama serve
```

**Terminal 2: the coordinator node** (it also hosts a model)

```bash
GUTHI_ROUTING__METHOD=accuracy GUTHI_PLACEMENT__POLICY=team_coverage \
uv run guthi node --coordinator --region ktm --port 8100 \
  --catalogue catalogue/experts_pool.yaml
```

Wait for `guthi node starting`. Its DHT address is written to `data/dht_addresses.txt`.

**Terminals 3, 4, 5: host nodes** (a new port and data folder for each)

```bash
GUTHI_ROUTING__METHOD=accuracy GUTHI_PLACEMENT__POLICY=team_coverage \
GUTHI_DATA_DIRECTORY=data/node2 \
uv run guthi node --region ktm --port 8101 \
  --bootstrap "$(head -1 data/dht_addresses.txt)" \
  --catalogue catalogue/experts_pool.yaml
```

Next hosts: `data/node3` with `--port 8102`, `data/node4` with `--port 8103`, and so on. Four
nodes (2 combiners, then qwen3:4b-instruct and qwen2.5:7b) are enough on one Mac and keep
memory moderate.

**Terminal 6: ask**

```bash
uv run guthi ask "A train travels 60 km in 45 minutes. What is its speed in km/h?"
uv run guthi ask "Which vitamin deficiency causes scurvy?" --deadline 30
uv run guthi ask "..." --node http://127.0.0.1:8101    # through another node
```

Stop with Ctrl+C in each node terminal: hosts first, coordinator last.

- Another region: change `--region`, e.g. `pkr`.
- Other computers on the same network: set `GUTHI_LISTEN_HOST` to that computer's network
  address and pass the coordinator's DHT address to `--bootstrap`.

## 6. Experiments without starting nodes by hand

```bash
# Emulation: many nodes on one Mac, real models
uv run guthi emulate configs/scenarios/emulation_single_mac.yaml

# Simulation: 500 peers, recorded answers, no models (about 1.5 min each)
uv run guthi simulate run configs/scenarios/simulation_accuracy_routing.yaml --seeds 3          # gap filling, 20 s
uv run guthi simulate run configs/scenarios/simulation_team_coverage.yaml --seeds 3              # team coverage, 20 s
uv run guthi simulate run configs/scenarios/simulation_team_coverage_deadline_25.yaml --seeds 3  # team coverage, 25 s
uv run guthi simulate run configs/scenarios/simulation_team_coverage_deadline_30.yaml --seeds 3  # team coverage, 30 s

# Reports and charts
uv run guthi evaluate report
uv run guthi evaluate plot data/simulations/<run folder>
```

Results so far: `docs/results/`. Decisions and their reasons: `docs/decisions.md`.

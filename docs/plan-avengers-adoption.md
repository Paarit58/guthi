# Plan: adopting Avengers-style routing (draft, 2026-11-23)

Part of `docs/thesis-plan.md` (Part 1). Status: **Phases A and B done (2026-11-23); Phase C (the overnight run) next.**

## The idea in brief

1. **Clusters from questions.** Embed the calibration questions (MiniLM) and group them with
   k-means into about 20 topic clusters. A cluster is a region of meaning, so any new
   question, however new, goes to the cluster with the nearest centre. A question far from
   every centre is "unfamiliar" and falls back to the strongest all-round model (and can be
   logged to grow the calibration set later).
2. **An accuracy map.** Every model answers every calibration question (the traces); the map
   records each model's accuracy per cluster.
3. **Routing.** A new question goes to its nearest cluster, then to the top 2 to 3 models in
   that cluster's row; the client asks hosts running those models (next best if one is not
   reachable in time). The combiner merges their answers (Mixture-of-Agents' aggregator idea).

What changes and what stays:
- Routing picks **models** by measured accuracy, not expert **types** by topic similarity.
  The "always add general" rule disappears.
- The catalogue stays a **list of models** (size, memory, tier, optional topic label).
- The **combiner stays a role**. The general 4B model is both a candidate expert (used only
  where it is measured best) and the combiner.
- Placement, DHT, heartbeats, churn, repair and the API are unchanged for now.
- `routing.method: similarity | accuracy` keeps the current method for comparison and as a
  fallback when no routing profile exists.

Reference: [The Avengers (arXiv 2505.19797)](https://arxiv.org/pdf/2505.19797) used ten
7 to 8B open models, picked automatically from 22, on 15 datasets in 5 areas (math, code,
logic, knowledge, affective); confirmed models include Qwen2.5-7B-Instruct,
Qwen2.5-Coder-7B-Instruct, DeepSeek-R1-Distill-Qwen-7B, Llama-3.1-8B-Instruct,
cogito-v1-preview-llama-8B and Fin-R1. We copy the **method**, not the exact list: their
models assume a server with every model loaded and no deadline.

## Phase A: the setup (decided 2026-11-23: one night, about 12 hours)

Checked on the target machine: Apple M5, 24 GB, 722 GB free disk; every model below exists
in the Ollama library and both new benchmarks exist on Hugging Face (`allenai/ai2_arc`,
`lukaemon/bbh`). The full 9-model, 1,200-question setup would take about 20 to 22 hours
(two nights), so the first run is trimmed to fit one night.

### Model pool: 6 candidates in two tiers, plus the baseline

| Tier | Models | Why | Fits |
| --- | --- | --- | --- |
| Small (1.5 to 4B) | `qwen3:1.7b`, `qwen3:4b-instruct`, `qwen2-math:1.5b`, `medgemma:4b` | one strong general model, the specialists, and the small single-model baseline | any laptop (3 GB+) |
| Medium (7 to 8B) | `qwen2.5:7b` (first night); `llama3.1:8b` on a later night | a second model family, as in the Avengers' mix | stronger laptops (8 GB+) |
| Big baseline only | `qwen3:14b`, on the first **100 test questions per area** | the target to beat; not routed (so no calibration needed) and never placed in the swarm | — |

- Combiner: `qwen3:4b-instruct` (small tier) or `qwen2.5:7b` (medium tier).
- **Left out of the first run:** `qwen2.5-coder:3b`, `qwen2.5-coder:7b` (no code area yet)
  and `qwen2.5-coder:1.5b` (weak in the pilot: 40 / 55 / 60%). Traces are resumable, so
  they can be added on a later night without redoing anything.
- Avoid reasoning models (e.g. DeepSeek-R1-Distill): they think at length and miss the
  deadline, as `qwen3:4b` and MedGemma 1.5 did (decisions D59, D61).
- As in the paper, the calibration traces pick the final team: a model that is never best in
  any cluster is dropped.

### Questions: 1,000 in 4 areas (code later)

| Area | Benchmarks | Calibration | Test |
| --- | --- | --- | --- |
| Math | GSM8K | 100 | 150 |
| Knowledge | MMLU general subjects + ARC | 100 | 150 |
| Medical | MedMCQA + MMLU medical subjects | 100 | 150 |
| Logic / reasoning | BIG-Bench Hard (short exact answers) | 100 | 150 |
| Code (later) | MBPP or HumanEval (answers checked by running the code) | — | — |

- Settings: `calibration_per_set: 100`, `test_per_set: 150` in `configs/evaluation.yaml`.
- Clusters: about 20, so about 20 calibration questions per cluster (rule of thumb: at least
  10 to 20).
- Uncertainty: about ±8 points per area and ±4 overall at 150 test questions per area:
  enough to show an 8 to 10 point difference, not a 2 to 3 point one.

### Time budget

| Part | About |
| --- | --- |
| 4 small models × 1,000 questions | 4 h |
| 2 medium models × 1,000 questions | 5 h |
| `qwen3:14b` × 600 test questions | 2.5 h |
| Combiner runs on disagreeing teams | 1 h |
| **Total** | **12 to 13 h, one night** |

New downloads: `qwen2.5:7b`, `llama3.1:8b`, `qwen3:14b` (about 19 GB).

## Phase B: code changes (about 1 to 2 days)

1. Benchmark loader: add ARC and BIG-Bench Hard.
2. Routing profile: cluster the calibration questions and build the per-cluster accuracy
   table (`guthi skills build` writes it to `catalogue/routing/`).
3. Domain `AccuracyRouter`: nearest cluster, top 2 to 3 models, next best if unreachable;
   setting `routing.method`.
4. Catalogue: list of models with tiers; the combiner stays a role.
5. Trace report, simulator and combiner traces use the same router (fixes the combiner
   mismatch: the combiner is recorded on the teams this router actually forms).
6. Tests, and a `docs/decisions.md` entry for each change.

## Phase C: overnight traces, in 4 batches (about 12 hours, resumable)

Measured on the target Mac (pilot speeds; the 7B and 14B speeds are estimated from model
size, ±25%): the original plan (6 models, 14B on 600 questions) would take about 17.4 h.
To fit one night: `llama3.1:8b` waits for a later night, and the 14B answers the first
100 test questions per area (400). Each batch can be stopped with Ctrl+C and restarted.

| Batch | Command | Time | Peak memory |
| --- | --- | --- | --- |
| 1 | `guthi evaluate traces --models qwen3:1.7b --models qwen3:4b-instruct --models qwen2-math:1.5b --models medgemma:4b` | 4.8 h | 5.7 GB |
| 2 | `guthi evaluate traces --models qwen2.5:7b` | 3.75 h | 7.0 GB |
| 3 | `guthi evaluate traces --models qwen3:14b` | 2.9 h | 11.6 GB |
| 4 | `guthi evaluate traces --finish` (clusters, combiner, report; refuses if any answer is missing) | 0.8 h | 7 GB |
| | **Total** | **about 12.2 h** | |

Before starting: close Brave, Chrome and VS Code (about 7.7 GB), run from the macOS Terminal
(so closing VS Code does not stop it), keep the Mac plugged in, and start Ollama with
`OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve`.
Prefix each batch with `caffeinate -i -s uv run` (the screen may sleep, the Mac may not).

## Phase D: results (about 1 day)

1. **Centralised (traces):** Avengers-style team vs best small model vs best medium model vs
   `qwen3:14b`, per area, with about ±8 points uncertainty at 150 test questions per area.
2. **Peer-to-peer:** simulator sweeps (churn 0 to 40%, deadline 10 to 30 s, network delay
   ×1 and ×3, 50 to 500 peers, placement policies) and validation against a light emulation.
3. Update `docs/thesis-plan.md` with the findings.

## Phase E: research contribution — accuracy-aware placement (planned 2026-11-25)

### Why

The first simulation (`docs/results/2026-11-25-simulation-accuracy-routing.md`) reached 69.3%
against 77.8% for the ideal team. Routing was right; **placement** was the problem. Gap
filling places, per region, each expert *type* with the *largest* variant that fits. With
accuracy routing the types are only prompts, and the router asks for specific models. Because
qwen3:4b-instruct (2.5 GB) beats qwen2.5:7b (4.7 GB), "largest" never placed the most accurate
model as an expert, and about 55% of questions missed a model of their ideal team.

Placing one model per cluster does not work either: the same model leads most clusters
(qwen3:4b-instruct is in the team of 19 of 20). So the clusters are used to compute **how much
each model is needed**, and placement places models by that need.

### The design: team-coverage placement (a new placement policy)

The coordinator does all of it; it reads the same routing profile every node has
(`catalogue/routing/profile.json`). One model per node, as before.

1. **Combiners first.** At least 2 combiners in the swarm (the existing rule), but on each
   node the *most accurate* combiner model that fits memory and the 6 s combiner budget, not
   the largest (accuracy from the recorded combiner traces).
2. **Need per model.** For every cluster, its question share (from the profile at first,
   later from live traffic) is added to each model in its team:
   `need(model) = sum of share(cluster) for clusters whose team contains the model`.
   From the one-night profile: qwen3:4b-instruct about 96%, qwen2.5:7b about 78%,
   medgemma:4b about 26%, qwen3:1.7b and qwen2-math 0% (backups only).
3. **Coverage per region.** Every region hosts each needed model at least once, most-needed
   first, each on a node where it fits memory and answers within the 14 s expert budget.
4. **Copies by need.** Spare capable nodes get further copies, so that each model's capacity
   follows its need.
5. **Value, not size, per node.** On each node the chosen model is the one with the highest
   `need × chance of answering in time on this node`, so a strong model is not put on a slow
   node where it would miss the deadline.
6. **Weak nodes get backups.** Nodes too slow for a needed model get the next-best models of
   the clusters (the router's fallback when a team host leaves).
7. **Repair** as before: when a host leaves, its model goes to another free node, by need.

### Example: one region with 7 nodes

| Node | Old (largest that fits) | New (team coverage) |
| --- | --- | --- |
| GPU-12 | combiner qwen2.5:7b | combiner qwen2.5:7b (step 1) |
| Mac B | combiner qwen3:4b-instruct | combiner qwen3:4b-instruct (step 1) |
| Mac A | general qwen2.5:7b | **qwen3:4b-instruct** (step 3, most needed) |
| GPU-24 | math qwen2-math | **qwen2.5:7b** (step 3) |
| Mac C | medical medgemma | medgemma (step 3) |
| Laptop A | general qwen3:1.7b | qwen3:1.7b (step 6, backup) |
| Laptop B | math qwen2-math | qwen2-math (step 6, backup) |

A medical question in cluster 2 (team qwen3:4b-instruct + medgemma) then gets its ideal team
(Mac A + Mac C). If Mac A leaves, the router takes the next best for cluster 2 (qwen2.5:7b on
GPU-24) and the coordinator repairs qwen3:4b-instruct onto another node.

### Steps

1. Domain (tests first): a `ModelNeed` computed from the routing profile; a
   `TeamCoveragePolicy` next to gap filling (same `CoveragePolicy` hook), choosing models
   instead of types; the fit check reused per model.
2. Settings: `placement.policy: team_coverage` (gap filling stays the default, so emulation
   and earlier results are unchanged).
3. Simulation: the same scenario with `team_coverage`, 3 seeds, compared with gap filling
   (69.3%) and the ideal team (77.8%). No models run.
4. Later refinements, one at a time: a longer combiner reserve or a stronger combiner on
   disagreements; the cascade (a third expert on disagreement) as fallback; need weighted
   by how much a model beats the next best in each cluster (start with the simple version).

### Why it is a contribution

The Avengers routes but assumes every model is always available; Petals and BloomBee place
model layers for speed. Placing whole expert models in a peer-to-peer swarm by a per-cluster
accuracy profile, under churn and deadlines, is not covered, and the simulation gives a
measured gap to close (8.5 points).

## Status

- Phase A decided (2026-11-23): the 12-hour setup above.
- Phase B done (2026-11-23): accuracy routing, ARC and BIG-Bench Hard, the model pool and
  the 12-hour config (decisions D69 to D71); branch `step-14-accuracy-routing`. The 1,000
  questions are already sampled in `data/traces/questions.jsonl`.
- Phase C done (2026-11-24): both batches (`docs/results/2026-11-24-traces-batch1.md`,
  `docs/results/2026-11-24-traces-batch2.md`).
- First simulation done (2026-11-25): 69.3% vs 77.8% ideal; placement is the cause.
- Next: Phase E, team-coverage placement. No models, traces or emulations are run without asking.
- Later nights: add the coder models and the code area; optionally raise test questions to
  200 per area for tighter results.

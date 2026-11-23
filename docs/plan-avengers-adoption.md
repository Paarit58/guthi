# Plan: adopting Avengers-style routing (draft, 2026-11-23)

Part of `docs/thesis-plan.md` (Part 1). Status: **proposed, waiting for go-ahead**; nothing
below has been run or changed yet.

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

## Phase A: decide the setup (no running)

### Model pool: 9 candidates in two tiers

| Tier | Models | Fits |
| --- | --- | --- |
| Small (1.5 to 4B) | `qwen3:1.7b`, `qwen3:4b-instruct`, `qwen2-math:1.5b`, `qwen2.5-coder:3b`, `medgemma:4b` | any laptop (3 GB+) |
| Medium (7 to 8B) | `qwen2.5:7b`, `qwen2.5-coder:7b`, `llama3.1:8b` | stronger laptops (8 GB+) |
| Big baseline only | `qwen3:14b` | the target to beat; never placed in the swarm |

- Combiner: `qwen3:4b-instruct` (small tier) or `qwen2.5:7b` (medium tier).
- Avoid reasoning models (e.g. DeepSeek-R1-Distill): they think at length and miss the
  deadline, as `qwen3:4b` and MedGemma 1.5 did (decisions D59, D61).
- As in the paper, the calibration traces pick the final team: a model that is never best in
  any cluster is dropped.

### Questions: 4 areas now, code later

| Area | Benchmarks | Calibration | Test |
| --- | --- | --- | --- |
| Math | GSM8K | 100 | 200 |
| Knowledge | MMLU general subjects + ARC | 100 | 200 |
| Medical | MedMCQA + MMLU medical subjects | 100 | 200 |
| Logic / reasoning | BIG-Bench Hard (short exact answers) | 100 | 200 |
| Code (later) | MBPP or HumanEval (answers checked by running the code) | — | — |

About 1,200 questions for 4 areas (1,500 with code). Sizes are settings in
`configs/evaluation.yaml`. Clusters: about 20 (rule of thumb: at least 10 to 20 calibration
questions per cluster).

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

## Phase C: overnight traces (about 14 to 16 hours, resumable)

All questions × the 9 pool models, plus the `qwen3:14b` baseline and the combiner runs on
disagreeing teams. Can span two nights. The 90 pilot answers can be reused (same question
ids) where the questions are kept.

## Phase D: results (about 1 day)

1. **Centralised (traces):** Avengers-style team vs best small model vs best medium model vs
   `qwen3:14b`, per area, with about ±7 points uncertainty at 200 test questions per area.
2. **Peer-to-peer:** simulator sweeps (churn 0 to 40%, deadline 10 to 30 s, network delay
   ×1 and ×3, 50 to 500 peers, placement policies) and validation against a light emulation.
3. Update `docs/thesis-plan.md` with the findings.

## Phase E: research contribution

**Accuracy-aware placement**: use the same accuracy map to place, on each joining node, the
model that adds the most expected accuracy for its region's questions (the `CoveragePolicy`
hook), and compare it with gap filling and random placement at scale.

## Decisions needed from Paarit

1. The model pool above, or changes to it.
2. The question areas and sizes (code now or later).
3. Go-ahead for Phase B. No models, traces or emulations are run without asking.

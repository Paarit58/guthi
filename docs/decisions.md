# Decision log

Every decision taken while building Guthi that the task files or the design docs did not
fix, with the exact reason, the alternative, and where it lives in the code. Each one is
already applied and reflected in `docs/design/`; all are **awaiting review** by Paarit.
To change one, edit the code named in "Where", update `docs/design/`, and mark it here.

Status: `applied` (in the code, not reviewed yet), `approved`, `changed`.

## Open checks that were not run

These are not decisions but acceptance checks that need things the development machine
did not have. Nothing is blocked on them; they are listed so they are not forgotten.

| Check | Task | Needs | Command |
| --- | --- | --- | --- |
| ~~Ollama adapter against a real Ollama~~ **done 2026-11-18** (passed after giving the test 256 tokens) | 4 | Ollama + `qwen2-math:1.5b` | `uv run pytest -m ollama` |
| ~~`guthi node` + `guthi ask` with real models~~ **done 2026-11-20**: correct answers (Rs 162 in 3.2 s after D59; 12.4 s before) | 5 | Ollama + all models, `embed` extra | see README |
| 30-minute emulation with churn, at least one departure and repair, overruns under 5% (run 1, 2026-11-20: works, but 29% overruns and 0 repairs; run 2, 2026-11-21, single-Mac scenario: 20 repairs, 10.5% overruns, 35% timeouts from MedGemma 1.5 (D61); see `docs/results/`) | 7 | Ollama + all models | `uv run guthi emulate configs/scenarios/emulation_small.yaml` |
| Benchmark traces: every model on 1,200 questions, matching check, combiner traces (about 1 to 2 days unattended) | 8 | Ollama + all models, `embed` extra, internet for Hugging Face | `uv run guthi evaluate traces` |
| Set the default selection rule from the trace report in `configs/node.example.yaml` and how-it-works.md | 8 | the trace report | read `data/reports/traces.md` |
| Experiments and charts (B1, E2, E3 x6, E4 x3, 3 seeds each, 30 min per run: about 16 hours) | 9 | the traces above + Ollama | `uv run guthi evaluate run configs/scenarios/experiments/<name>.yaml`, then `uv run guthi evaluate plot <ids...>` |
| Skill profiles for all MVP experts from real traces | 12 | the traces above | `uv run guthi skills build` |
| Simulator on real traces: 500 peers, 1 hour (25 s on synthetic traces) | 10 | the traces above | `uv run guthi simulate run configs/scenarios/simulation_500_peers.yaml --seeds 3` |
| Sweep E3 to E6 with B2 to B4 at 50, 200, 500 peers (79 configurations x 3 seeds) | 11 | the traces above | `uv run guthi simulate sweep configs/scenarios/simulation_500_peers.yaml`, then `uv run guthi evaluate plot data/simulations/sweep --with-baselines` |
| Validation report (simulator vs emulation) | 11 | an emulation experiment with real Ollama | see `configs/scenarios/simulation_emulation_small.yaml`, then `uv run guthi evaluate validate ...` |
| CI green on macOS for PRs #1 and #2 | 1 | a free GitHub macOS runner (jobs were cancelled twice for lack of capacity; PR #3, which contains the same code, passed on macOS) | re-run the job |

---

## Decisions taken on 2026-11-18 (open questions resolved by judgement)

### D75. Longer-deadline runs for team-coverage placement: 25 s and 30 s — applied (2026-11-25)
- **What:** `configs/scenarios/simulation_team_coverage_deadline_25.yaml` and `..._30.yaml`,
  identical to `simulation_team_coverage.yaml` except `routing.deadline_s`. The combiner
  reserve stays 6 s, so the expert budget grows from 14 s to 19 s and 24 s.
- **Why:** with team coverage, 31% of questions lost an expert answer to the deadline, and
  20% of qwen3:4b-instruct's recorded answers take over 14 s. Two longer deadlines show how
  much of the 7.3-point gap to the ideal is time, and what latency it costs. 25 s and 30 s
  match the deadlines of the E3 experiments (10, 20, 30 s) and one step between.
- **Note:** the fit check uses the expert budget, so placement can also change (a model may
  fit a slower host); that is part of what a longer deadline means, so it is kept.

### D74. Team-coverage placement: place the models the accuracy router needs — applied (2026-11-25)
- **What:** a new placement policy `team_coverage` (`domain/placement/team_coverage_policy.py`,
  need from `domain/placement/model_need.py`) and a model-aware repair
  (`RepairPlanner(is_model_aware=True)`). A model's need is the share of calibration
  questions whose cluster team contains it. On join: (1) combiners until 2, the most accurate
  combiner model that fits; (2) the most-needed model missing in the region; (3) copies by
  need per copy, with combiners competing at `placement.combiner_calls_per_question`;
  (4) backups (models in no team) on hosts too weak for every needed model. Gap filling stays
  the default; `configs/scenarios/simulation_team_coverage.yaml` runs the new policy.
- **Why:** the first simulation (69.3% vs 77.8% ideal) showed gap filling never placed
  qwen3:4b-instruct as an expert, because it picks the largest variant per type and that
  model is smaller than qwen2.5:7b. Placing per cluster would put the same model everywhere
  (it leads 19 of 20 clusters), so clusters are turned into a need per model instead.
- **Judgement calls:**
  - *Need from calibration question counts*, not live traffic: it is available from the first
    node and is stable. Live demand per model can replace it later.
  - *"Chance of answering in time" is the fit check* (yes or no) for now, not a probability:
    the fit check already uses the time budget; a graded value is a later refinement.
  - *Combiner accuracy = the model's overall calibration accuracy*: the recorded combiner
    accuracy (62% vs 64% when one expert is right) is too close and too small a sample to
    rank by, and the profile is already shipped to every node.
  - *combiner_calls_per_question = 0.26*: 156 of 600 test teams disagreed in the one-night
    traces. Gap filling never added combiner copies, so 2 combiners served 500 peers; this
    lets combiners get copies like experts.
  - *A copy is counted by (type, model)*: the same model as a combiner is not a copy of it as
    an expert.
  - *A real node without a routing profile falls back to gap filling* and logs
    `node.placement.fallback`, the same rule as accuracy routing.
- **Where:** also `config/node_settings.py` (`policy`, `combiner_calls_per_question`),
  `domain/placement/policy_factory.py`, `domain/placement/placement_policy.py`
  (`count_model_copies`), `simulation/simulation_engine.py`, `services/node/node_runtime.py`,
  `docs/design/how-it-works.md` (section C2).

### D73. A simulation scenario for accuracy routing with the pool traces — applied (2026-11-25)
- **What:** `configs/scenarios/simulation_accuracy_routing.yaml`: the same 500 peers, churn
  and workload as `simulation_500_peers.yaml`, with `routing.method: accuracy`, `team_size: 2`,
  `catalogue_file: catalogue/experts_pool.yaml` and `traces_directory: data/traces`.
- **Why:** the scenario defaults point to `catalogue/experts.yaml` and similarity routing, whose
  models are not in the one-night traces; the simulation must place and route the same 5 pool
  models that were recorded, so its accuracy can be compared with the ideal team result
  (docs/results/2026-11-24-traces-batch2.md). The 500-peer setup is kept unchanged so results
  stay comparable with the earlier simulations.
- **Note:** placement still picks the largest variant that fits, not the most accurate one, so
  qwen3:4b-instruct may be placed less often than qwen2.5:7b; the simulation will show how much
  that costs (input for accuracy-aware placement, research direction in docs/thesis-plan.md).

### D72. A model that fails to answer is recorded as a wrong answer — applied (2026-11-24)
- **What:** when the model server replies with an error for a question (the model itself
  failed), the trace records an answer `[no answer: <error>]` counted as wrong, with 0 tokens
  and 0 s. When the server could not be reached at all, nothing is recorded, so the next run
  tries again.
- **Why:** in the first overnight batch, `qwen2-math:1.5b` fell into a repetition loop on one
  MedMCQA question and Ollama aborted it ("token repeat limit reached"). Models run at
  temperature 0, so retrying gives the same failure; skipping it left the answer "missing"
  forever and `guthi evaluate traces --finish` would never run. Not answering is a wrong
  answer for a benchmark, so this is also the honest score.
- **Where:** `domain/errors.py` (`ModelServerError.status_code`),
  `adapters/model_server/ollama_model_server.py`, `evaluation/trace_collector.py`.

### D69. Avengers-style accuracy routing — applied (2026-11-23)
- **What:** a new routing method next to the existing one (`routing.method: similarity |
  accuracy`). Calibration questions are embedded (MiniLM) and grouped by spherical k-means
  (20 clusters, seeded, k-means++ start). Each model's accuracy per cluster comes from the
  traces, smoothed toward its overall accuracy as if 5 extra questions were answered at
  that rate. A new question goes to its nearest cluster; the client asks hosts running the
  `team_size` (2) most accurate models for it, skipping a model with no host in time for the
  next best. A question less similar than 0.2 to every centre is "unfamiliar" and uses the
  models' overall accuracy. The combiner merges the answers as before.
- **Why:** prior work shows routing by *measured* accuracy works (The Avengers, AAAI-26:
  ten 7 to 8B models beat GPT-4.1 on 10 of 15 datasets); our similarity routing picks by
  topic only, and the pilot showed that is not enough. It needs no training and uses the
  embeddings and calibration traces we already have (docs/plan-avengers-adoption.md).
- **Choices:** k-means in numpy (no new dependency); smoothing so a cluster with few
  questions is not over-trusted; combiner traces are keyed by the exact *models* combined
  (`combined_ollama_models`), so the trace report, the simulator and the recorded combiner
  results all use the same teams (this fixes the combiner mismatch found in the pilot
  simulation). The live node reads `catalogue/routing/profile.json` and falls back to
  similarity routing (with a warning) when it is missing.
- **Where:** `domain/models/routing_profile.py`, `domain/routing/accuracy_router.py`,
  `domain/routing/host_selector.py` (`select_hosts_for_models`),
  `evaluation/routing_profile_builder.py`, `services/client/question_service.py`,
  `simulation/simulation_engine.py`, `evaluation/trace_report.py`.

### D70. Two more benchmark areas: ARC (knowledge) and BIG-Bench Hard (logic) — applied (2026-11-23)
- **What:** ARC-Challenge joins the knowledge ("general") set: calibration from its train and
  validation splits, test from its test split; only questions with exactly four options.
  A new "logic" set from BIG-Bench Hard (`lukaemon/bbh`), 25 of its 27 tasks
  (`dyck_languages` and `word_sorting` need free-form answers). BBH has one split, so it is
  divided in two by question id. Its questions end with "End with 'Answer: <your answer>',
  using the exact form of the options."
- **New answer kind `label`:** a short exact answer (yes/no, true/false, valid/invalid, or an
  option letter up to (R)) read after "Answer:" and normalised ("(B)" → "b",
  "**Yes**" → "yes"); the two arithmetic BBH tasks keep the number kind.
- **Why:** the Avengers' results span five areas; with three our clusters and accuracy map
  would only cover math, knowledge and medicine. Code is left for later (it needs the
  generated code to be run to check it).
- **Where:** `evaluation/benchmark_loader.py`, `domain/combining/answer_extractor.py`,
  `evaluation/answer_scorer.py`.

### D71. The model pool, single-model baselines and the one-night setup — applied (2026-11-23)
- **What:** `catalogue/experts_pool.yaml` lists the 6-model pool (qwen3:1.7b,
  qwen3:4b-instruct, qwen2.5:7b, llama3.1:8b as general variants; qwen2-math:1.5b; medgemma:4b)
  and the combiners; the main `catalogue/experts.yaml` is unchanged, so emulation behaves as
  before. `configs/evaluation.yaml` now runs 4 areas × (100 calibration + 150 test),
  accuracy routing, team of 2, and `baseline_models: [qwen3:14b]`, traced on the **test**
  questions only (it is never routed, so it needs no calibration). A model outside the
  catalogue answers with the general expert's prompt.
- **Why:** fits one night (about 12 to 13 hours; docs/plan-avengers-adoption.md); the medium
  models are listed as general variants only so placement can put them on hosts; routing
  itself ignores types.
- **Fitted to one night (measured):** the full plan would take about 17.4 h, so the first
  night drops `llama3.1:8b` (added on a later night) and runs the 14B on the first 100
  test questions per area (`baseline_test_per_set: 100`): about 12.2 h. The work is split
  into batches with `guthi evaluate traces --models ...` (answers only) and `--finish`
  (clusters, combiner, report), which refuses to run while any planned answer is missing,
  so clusters are never built from incomplete data.
- **Data:** the earlier 1,200-question sample (3 areas) was moved to
  `data/traces_old_sample_2026-11-18/`, so the new run samples the 4 areas afresh.

### D61. `medgemma:4b` instead of `medgemma1.5:4b`; its reasoning markers are removed — applied (2026-11-22)
- **What:** the medical expert is now `medgemma:4b` (MedGemma 1, same 3.3 GB size). The
  Ollama adapter also removes anything up to `<unused95>`, MedGemma 1.5's end-of-reasoning
  marker, as it already does for `</think>`.
- **Why:** in the second emulation run (`docs/results/2026-11-21-emulation-single-mac.md`)
  medical answers took a median of 43 s and 1,024 tokens (the safety cap), so they always
  missed the 14 s budget and slowed the shared GPU for every other expert. MedGemma 1.5
  writes a long hidden reasoning section (`<unused94> thought ... <unused95>`) before every
  answer; Ollama does not treat it as thinking, so `think: false` cannot turn it off
  ("How long does a common cold last?": 410 tokens, 9.4 s). `medgemma:4b` answers directly:
  25 tokens in 0.5 s for the same question, 37 tokens for the resting heart rate, and 498
  tokens (11.5 s) for snake-bite first aid; all correct, all ending with "Answer:" when asked.
- **Alternative:** keep MedGemma 1.5 and strip its reasoning (still pays the time), or give
  medical a longer budget.
- **Setup:** `ollama pull medgemma:4b`; `medgemma1.5:4b` is no longer used.
- **Where:** `catalogue/experts.yaml`, `catalogue/experts_large_only.yaml`,
  `adapters/model_server/ollama_model_server.py` (`remove_reasoning`), design docs.

### D60. An emulation scenario sized for one Mac — applied (2026-11-21)
- **What:** `configs/scenarios/emulation_single_mac.yaml`: 12 `mac_16` nodes in 2 regions
  (7 ktm, 5 pkr), 1 question per 20 s for 60 minutes, churn 20% offline (10 min on,
  2.5 min off). Ollama started with `OLLAMA_NUM_PARALLEL=2 OLLAMA_MAX_LOADED_MODELS=4`.
- **Why:** the first run (`docs/results/2026-11-20-emulation-small.md`) was not valid:
  one shared GPU served 8 nodes at 1 question per 5 s (29% overruns), the `gpu_24` class
  slowed every Mac node 2.5x, and 6 hosts in 4 regions left code and medical unplaced and
  repair without a candidate. This scenario keeps the GPU mostly idle, runs hosts at the
  Mac's real speed, and places both combiners plus all 4 experts and a spare in each region
  (checked in the simulator: ktm = 2 combiners, general, math, code, medical, general;
  pkr = general, math, code, medical, general).
- **Ollama settings:** 2 requests at once because one question's experts are asked in
  parallel; with 1, the second always waited for the first and counted as an overrun.
  Ollama's own timing then includes the shared-GPU slowdown, so overruns still flag any
  real queueing beyond that. 4 loaded models: the 4 different models placed stay in memory
  (about 9 GB of 24 GB), so none is swapped in and out.
- **Not a substitute** for realistic scale: large swarms and timing at scale belong to the
  simulator (step 10), validated against a light emulation (step 11).

### D59. `qwen3:4b-instruct` instead of `qwen3:4b`; leaked reasoning is removed — applied (2026-11-20)
- **What:** the larger general variant and the smaller combiner are now
  `qwen3:4b-instruct` (same size, 2.5 GB). The Ollama adapter also removes anything up to
  `</think>` from an answer.
- **Why:** the first real run (`guthi ask`, step 5 check) answered correctly (Rs 162) but
  the answer contained the model's whole chain of thought, ending in `</think>`, and took
  12.4 s of the 14 s expert budget. The Ollama library's `qwen3:4b` tag is now the
  thinking-only 2507 build: it reasons even with `think: false` and puts the reasoning in
  the answer text (checked on Ollama 0.40.16: "What is 2+2?" gave 120 tokens of reasoning).
  `qwen3:4b-instruct` is the non-thinking build of the same model: "2 + 2 = 4." in 9 tokens.
  `qwen3:1.7b` still obeys `think: false` and is unchanged.
- **Alternative:** keep the thinking model and allow longer deadlines (it spends most of
  its time reasoning), or use `qwen2.5:3b` as the larger general model.
- **Setup:** `ollama pull qwen3:4b-instruct`; the plain `qwen3:4b` is no longer used.
- **Where:** `catalogue/*.yaml`, `adapters/model_server/ollama_model_server.py`
  (`remove_reasoning`), design docs' model tables.

### D10. The combiner's typical answer is 200 tokens, not 300 — applied
- **What:** `catalogue/experts.yaml`, combiner `avg_answer_tokens: 200`.
- **Why:** with 300 tokens no combiner passed the fit check on realistic hardware: the
  combiner must answer within the 6 s reserve, and 300 tokens in 6 s needs 50 tokens/s on
  `qwen3:4b`, i.e. about 125 tokens/s on the 1 GB benchmark model, faster than an Apple
  Silicon laptop. Every emulation then had no combiner and never combined, which would
  hide the system's main mechanism. The combiner writes one final answer, not a full
  worked solution, so 200 tokens is a fair typical length; the prompt already tells it
  to state the number or option at the end.
- **Alternative:** raise `combiner_reserve_s` to 8 to 9 s (leaves the experts only 11 to
  12 s of the 20 s deadline), or change the fit rule for combiners. Both change the
  latency budget more than shortening the expected answer.
- **Revisit:** step 8 measures real combiner answer lengths and speeds; replace 200 with
  the measured mean.
- **Where:** `catalogue/experts.yaml`.

### D11. The emulation reference speed is 100 tokens/s, not 60 — applied
- **What:** `configs/hardware_classes.yaml`, `reference_tokens_per_s: 100`.
- **Why:** this value is used only when emulation runs with recorded answers (CI); with
  Ollama the launcher measures the real speed. 100 tokens/s is closer to Apple Silicon on
  a 1.5B 4-bit model than 60, and with 60 no node class in the CI scenario could host a
  combiner even after D10, so the CI emulation never exercised combining.
- **Where:** `configs/hardware_classes.yaml`.

### D31. Retry once with the next-best host when a call fails — applied
- **What:** if a call to the chosen expert host (or combiner) fails, for example
  connection refused because the host just left, the client asks the next-best host of
  the same type, once, if one can still answer within the remaining time. The failed host
  goes into the penalty box as before.
- **Why:** a departed host's announcement stays in the DHT for up to 15 s. In the 2-minute
  churn emulation 11 of 42 questions came back as an instant "No answer in time", because
  the client picked a host that had just been killed and had no second try although
  almost the whole deadline was left. Retrying costs nothing when the first call succeeds
  and only uses time that would otherwise be wasted.
- **Alternative:** ask two hosts per type at once (doubles compute), or rely only on the
  penalty box (fails every question until the cache drops the host).
- **Limits:** at most 2 attempts per type (`MAX_ATTEMPTS_PER_TYPE`); retries are logged as
  `client.expert.retried`.
- **Where:** `services/client/question_service.py` (`_call_with_retry`),
  `domain/routing/host_selector.py` (`select_host_for_type`).

### D42. The default recorded answer runs at a realistic speed — applied
- **What:** with recorded answers and no matching recording, a host returns 200 tokens
  in 2 s (100 tokens/s) instead of 10 tokens in 0.5 s.
- **Why:** hosts learn their real speed from every answer (D25). At 20 tokens/s, after a
  few questions every replay host believed it was too slow for the 14 s budget, so
  clients found no usable host: 23 of 41 answers in the CI emulation were instant
  timeouts. With the fix: 41 of 41 reachable questions answered, 0 timeouts, median
  latency 3.4 s, 0 overruns (D10, D11 and D31 applied).
- **Where:** `services/node/node_runtime.py` (`REPLAY_DEFAULT_RESULT`).

### D43. MedMCQA questions come from its validation split only — applied
- **Why:** MedMCQA publishes no answers for its test split (every `cop` is -1), so test
  questions cannot be scored. Its validation split is divided in two halves by question
  id: one half joins the medical calibration pool, the other the test pool, so they never
  overlap. MMLU medical subjects add their own validation/dev (calibration) and test.
- **Where:** `evaluation/benchmark_loader.py`.

### D44. Traces are written as JSON lines during collection, Parquet at the end — applied
- **Why:** collection runs for one to two days; appending one line per answer means a
  crash or Ctrl+C loses at most one answer and the next run resumes where it stopped.
  Parquet (what the task asks for) is written from the JSON lines when a run finishes.
- **Where:** `evaluation/trace_store.py`.

### D45. Combiner traces use each type's smallest variant — applied
- **Why:** the task says "the default expert variants" without defining them; the smallest
  variant is the one every host that can run the type can run, and it keeps the number of
  combiner runs bounded (one set of answers per question).
- **Where:** `evaluation/trace_collector.py` (`_load_default_answers`), also E1 in the report.

### D46. Expert traces cover expert variants only; MMLU general excludes math subjects — applied
- Combiner-only models (`qwen2.5:7b`) are traced as combiners, not as experts (`qwen3:4b`
  is traced as a general variant anyway). The MMLU general set leaves out the medical
  subjects (they form the medical set) and the five mathematics subjects (math is the
  GSM8K expert's job), so each set targets one expert type.
- **Where:** `evaluation/trace_collector.py`, `evaluation/benchmark_loader.py`.

### D47. How the trace report recommends the selection rule — applied
- **Rule:** among ratio 0.7 to 0.95 and gap 0.01 to 0.1, recommend the one that most often
  keeps each calibration question's target type while keeping at most 2 types on average;
  ties go to fewer types, then to the ratio rule.
- **Why:** the design wants close matches kept and weak ones dropped, and warns that a pure
  ratio may keep 3 types almost every time; 2 types on average matches "at least two
  views" without paying for a third expert on most questions.
- **Where:** `evaluation/trace_report.py` (`recommend_selection_rule`).

### D48. Experiment scenarios — applied
- Every experiment is the 8-node `emulation_small` swarm, 30 minutes, benchmark test
  questions at 0.2 per second, 3 seeds. E3 scales the combiner reserve with the deadline
  (30%: 3 s, 6 s, 9 s) so a 10 s deadline still leaves the experts 7 s; at 20 s this is
  the default 6 s. E4 sets mean offline time for 10% and 20% offline (133 s and 300 s
  against 1,200 s online); 0% turns churn off (`churn.is_enabled: false`). B1 is one node
  with a general-only catalogue (`catalogue/general_only.yaml`).
- `guthi evaluate questions` samples and saves the benchmark questions without any model,
  so experiments can be set up before traces exist.
- **Charts:** deadline vs accuracy uses only runs without churn; churn vs accuracy only
  runs at 20 s and delay x1, so each chart varies one factor.
- **Where:** `configs/scenarios/experiments/`, `evaluation/experiment_runner.py`,
  `evaluation/result_plots.py`.

### F1. Finding: two combiners do not scale to hundreds of peers — not changed
- In a 500-peer simulation (synthetic traces, 2 questions per second) 19% of answers were
  `fallback`: the combiner was too busy or too slow. The placement rule asks for 2 combiners
  in the whole swarm and adds copies only of experts, so combiner capacity stays fixed
  while demand grows with the swarm.
- **Not changed** because it is the specified MVP rule and a result worth reporting.
  `placement.combiners_required` can be raised per scenario; a rule that scales combiners
  with demand (like expert copies) is a candidate improvement for the research layer.

### D49. In the simulator, answers agree only by their marked final values — applied
- **Why:** the real client compares free-text answers by embedding similarity, but the
  traces hold no embeddings of answers. Pairs without a marked value count as disagreeing
  (so the combiner runs), which may slightly overstate combining. Experts are prompted to
  end with "Answer: <value>", so most answers have one.
- **Where:** `simulation/simulation_engine.py`.

### D50. The simulator uses the step 8 matching scores instead of question vectors — applied
- **Why:** the scores are exactly what the expert matcher computes from the vectors; using
  them avoids storing 384-number vectors per question and gives identical selections.
- **Where:** `simulation/workload_generator.py`.

### D51. Simulator simplifications — applied
- All peers send heartbeats at the same moments (every 5 s and 10 s) instead of each on
  its own phase; all clients share one cache of announcements refreshed every 2 s; each
  client keeps its own delays and penalty box. The expiry rules are the real ones
  (`InMemoryRegistry`, run inside SimPy without waiting: `simulation/coroutine_runner.py`).
- Network: one-way delay = half the region round-trip time, no jitter or loss; a call to
  an offline peer fails after one round trip; work in progress is lost when a peer leaves.
- An assigned model takes `model_load_s` (10 s) to load (D52).
- An unrecorded combiner result counts as correct when any expert was right and is marked
  `assumed` (step 10 rule); its compute time is the combiner's typical answer length at
  the host's speed.
- **Where:** `simulation/*`.

### D52. Model load time of 10 s in the simulator — applied
- **Why:** loading a 1 to 5 GB model from disk into memory takes seconds; 10 s is a rough
  value for an SSD. It matters only after joins and repairs. Scenario field `model_load_s`.

### D53. Simulated speeds are absolute — applied
- A peer's speed = the reference class speed / its class speed factor, and an answer takes
  the trace's `compute_s` (recorded on the reference machine) x the speed factor. Unlike
  emulation (D36) no class is capped at the machine's speed.

### D54. Validation tolerance — applied
- The simulator matches emulation when accuracy differs by at most 5 points, median
  latency by at most 20%, 95th-percentile latency by at most 25%, and the latency
  distributions by a Kolmogorov-Smirnov distance of at most 0.2. Only emulation seeds with
  overruns under 5% are used.
- **Why:** with about 360 questions per 30-minute run, the 95% interval of an accuracy is
  about ±5 points, so a smaller tolerance could not be checked; latency is looser in the
  tail because the shared Ollama makes emulated tails pessimistic (known limitation).
- **Where:** `evaluation/validation_report.py`.

### D55. `speed_reference: fastest_class` makes the simulator time like emulation — applied
- **Why:** to compare the two on one scenario, both must give each class the same speed;
  with this option the simulator divides speed factors by the fastest class's, as the
  emulation launcher does (D36). Set `reference_tokens_per_s` to the speed the emulation
  measured. Used by `configs/scenarios/simulation_emulation_small.yaml`.

### D56. How the baselines are run — applied
- B1: the best general variant alone, from traces (`evaluation/baselines.py`), and as an
  emulation scenario (`b1_single_general`).
- B2: `routing.min_expert_types: 1` and `max_expert_types: 1` (new setting; the "add general
  if fewer than 2" rule needed a switch).
- B3: random placement (`b3_n<size>_random` in the sweep, also E5's random arm).
- B4: all peers with no network delay (`network.delay_multiplier: 0`) and no churn.
- B5: reference values only, labelled as such: about 170 s latency (the thesis floor model)
  and Llama 2 70B accuracy (GSM8K 56.8%, MMLU 68.9%; Touvron et al. 2023). No medical value.

### D57. The step 11 sweep — applied
- From `simulation_500_peers.yaml`, at 50, 200 and 500 peers (node groups scaled in
  proportion, sizes exact, one coordinator): E4 churn 0/10/20/40%; at 20% churn B2, B3 and
  E6 (`catalogue/experts_large_only.yaml`, without the 1.5B/1.7B variants that have a
  larger sibling); E3 deadline 10/20/30 s x delay x1/x3 without churn; and B4 once at the
  largest size. 79 configurations; `sweep.json` lists them for `guthi evaluate plot`.
- Charts hold the other factors fixed; charts that would need more than 12 labels
  (accuracy vs latency, latency boxes) are only drawn for smaller sets.

### D58. Research-layer hooks — applied
- One `create_placement_policy(name, ...)` used by real nodes and the simulator, so a
  scenario's `placement.policy` is the only change needed (`coverage` is a stub that
  raises `NotImplementedError`).
- Skill profiles: calibration questions sorted by id; the default (smallest) variant's
  traces; a missing trace counts as wrong. Overlap = the share of questions both types get
  wrong ("fail together"); coverage = the share at least one gets right.
- The coordinator reads `catalogue/skills/*.json` if present and posts them under
  `skills/<type>` every 300 s (expiry 900 s); SwarmState carries them to the policy.
- **Where:** `domain/placement/policy_factory.py`, `domain/models/skill_profile.py`,
  `evaluation/skill_profile_builder.py`, `services/coordinator/coordinator_service.py`.

---

## Process and tooling

### D1. Work in task groups — approved by Paarit (2026-11-17)
- Groups 1+2, 3+4, 5, 6+7, 8+9, 10+11+12; one branch and one PR per group, stacked.
- **Where:** `CLAUDE.md`.

### D2. Hivemind only on macOS and Linux; CPU-only torch on Linux and Windows — applied
- **Why:** hivemind 1.1.12 ships wheels only for macOS and Linux (its sdist needs Go and
  uvloop, which do not work on Windows). Torch from PyPI on Linux pulls several GB of CUDA
  libraries that CI and laptops do not need; the CPU index avoids that.
- **Where:** `pyproject.toml` (`dht` extra markers, `[tool.uv.sources]`).

### D3. ruff does not touch `docs/` — applied
- **Why:** ruff 0.17 also formats Python code blocks inside Markdown and rewrote the design
  doc. The design docs are exported from claude.ai and must stay verbatim.
- **Where:** `pyproject.toml` (`extend-exclude = ["docs"]`).

### D4. Slow tests are opt-in locally; CI runs them — applied
- **Why:** the Hivemind test takes about 45 s and the emulation test about 2 minutes;
  running them on every `pytest` would slow down normal work.
- **What:** markers `ollama`, `dht`, `emulation`; default `pytest` skips them; CI runs
  `pytest -m dht` (Linux, macOS) and `pytest -m emulation` (all three).
- **Where:** `pyproject.toml`, `.github/workflows/ci.yml`.

### D5. Only the top-level `data/` folder is ignored by git — applied
- **Why:** the pattern `data/` also ignored `tests/integration/data/`, so the test catalogue
  was never committed and CI failed on Ubuntu.
- **Where:** `.gitignore`.

## Data models and settings

### D6. Combiners have no examples file — applied
- **Why:** the combiner is never matched to questions, so example questions for it would
  be unused. Experts still must have one (validated).
- **Where:** `domain/models/expert_type.py`; design doc data models updated.

### D7. `bootstrap_addresses` defaults to an empty list — applied
- **Why:** the design's example lists a placeholder peer address; as a default it would
  make every node try to reach a machine that does not exist.
- **Where:** `config/node_settings.py`, `configs/node.example.yaml`.

### D8. YAML field names `share`, `coordinator`, `churn` kept — applied
- **Why:** the task says fields must match the design's YAML exactly, which wins over the
  naming rule that booleans start with `is_`.

### D9. New settings — applied
- `listen_host`, `data_directory`: where the node binds and stores its id and caches.
- `hardware` overrides (accelerator, GPU memory, model memory, speed): tests and emulation
  need fixed hardware; a real node leaves them empty and measures.
- `embedder.kind` (`sentence_transformer` or `hashing`), `model_server.replay_file`.
- `regions_file`, `dht.listen_addresses`, `registry.kind: relay` + `relay_address`,
  `emulation` (set only by `guthi emulate`).
- **Where:** `config/node_settings.py`, `configs/node.example.yaml`.

## Domain rules

### D12. One expert per host — applied
- **Why:** `/v1/assign` replaces a host's model (make-before-break), and a plan assignment
  is per node, so a host runs one model at a time. "A host with free memory" in the repair
  rule therefore means a live host with no assignment.
- **Where:** `domain/placement/*`.

### D13. For agreement, a value counts only after an answer marker — applied
- **Why:** the design's fallbacks (last number in the text, last standalone A to D) would
  give almost every free-text answer some value ("rest for 3 days" → 3), so two different
  free-text answers could "agree". Without a known answer kind only "Answer:", "####" or
  "answer is" count; the fallbacks stay for benchmark scoring, where the kind is known.
  Experts are prompted to end with `Answer: <value>`, so short answers still compare.
- **Where:** `domain/combining/answer_extractor.py`.

### D14. Extra domain errors: `ModelServerError`, `TransportError`, `RegistryError` — applied
- **Why:** adapters must re-raise library errors as domain errors; the design listed only
  three, none of which fits "Ollama failed" or "node unreachable".
- **Where:** `domain/errors.py`.

### D15. `plan.missing`: types that are not running in a region and no host there can run — applied
- **Why:** a type a host could run but does not (because it hosts something else) is not
  missing: repair or a new join can still place it.
- **Where:** `domain/placement/missing_type_finder.py`.

### D16. Expert selection edge cases — applied
- If the best score is 0 or negative, only the best type is kept (a ratio of a negative
  score is meaningless). General is added as a second opinion even if it has no score.
- **Where:** `domain/routing/expert_selector.py`.

### D17. Repair candidate order — applied
- Home region first, then other regions by round-trip time (unknown delay = farthest).
  Within a region: an idle host that fits, then a host whose current type has another copy
  in its region. Ties: lowest estimated answer time, then node id (deterministic).
- **Where:** `domain/placement/repair_planner.py`.

### D18. Placement details — applied
- Gap filling adds copies of experts only (combiners are counted swarm-wide); ties keep
  catalogue order. The random baseline chooses among all types, combiners included.
- **Where:** `domain/placement/gap_filling_policy.py`, `random_policy.py`.

## Services, API and node lifecycle

### D20. `node_runtime.py` may import adapters — applied
- **Why:** the design puts this composition root inside `services/`, but services must not
  import adapters. One import-linter exception for this file keeps both.
- **Where:** `pyproject.toml` (`ignore_imports`).

### D21. Heartbeat loops started in step 5 — applied
- **Why:** without host announcements (every 5 s), the coordinator entry and the client
  cache, a step 5 node stops working after 15 s. Step 6 added the rest.

### D22. `/v1/assign` replies at once and loads in the background — applied
- **Why:** pulling and loading a model can take minutes, longer than any sensible HTTP
  timeout. Plans older than the host's current version are ignored.
- **Where:** `api/routes/host_routes.py`, `services/host/host_service.py`.

### D23. Combiner reserve capped at half the deadline — applied
- **Why:** with a very short deadline (for example 5 s) a 6 s reserve would leave the
  experts no time at all.
- **Where:** `services/client/question_service.py`.

### D24. Queue length = waiting + running requests — applied
- **Why:** the estimate `(queue + 1) × answer time` must count requests the host is still
  working on, or a busy host looks free.
- **Where:** `services/host/request_queue.py`.

### D25. Running averages — applied
- A host's speed starts at its benchmark speed scaled by model size and moves 30% toward
  each measured answer speed. A client's network delay to a host is its round-trip time
  minus the host's own answer time, also averaged with weight 0.3.
- **Where:** `services/host/host_service.py`, `services/client/latency_tracker.py`.

### D26. Demand = sum of the clients' current 5-minute stats — applied
- **Why:** clients post their last 5 minutes every 30 s, so adding posts over an hour would
  count each question many times. The placement rule only compares demand per copy, so
  the 5-minute picture gives the same choice. `placement.demand_window_s` is kept for
  later use.
- **Where:** `services/coordinator/demand_tracker.py`.

### D27. Demand counts the selected expert types — applied
- **Why:** demand should show what users need, including types that had no host in time.
- **Where:** `services/client/demand_recorder.py`.

### D28. Ollama details — applied
- `compute_s` = prompt time + answer time (the combiner reads long prompts, so leaving out
  prompt time would underestimate it). Requests send `keep_alive: -1` so an assigned model
  stays loaded until unloaded.
- The node cannot set `OLLAMA_MAX_LOADED_MODELS` (Ollama reads it from its own
  environment); the setup commands set it.
- **Where:** `adapters/model_server/ollama_model_server.py`.

### D29. `HashingEmbedder` (no torch) — applied
- **Why:** CI and quick emulations must run without the 90 MB MiniLM model and torch. It
  is much weaker than MiniLM and is never used for results.
- **Where:** `adapters/embedder/hashing_embedder.py`.

### D30. Accelerator detection — applied
- Apple Silicon → Metal; anything else → CPU unless `hardware.accelerator` and
  `hardware.gpu_memory_gb` are set. **Why:** detecting NVIDIA or AMD memory needs shell
  tools (nvidia-smi), which the cross-platform rules forbid.
- **Where:** `services/node/hardware_profiler.py`.

### D32. Coordinator details — applied
- A rejoining node first loses its old assignment; `plan.missing` is recomputed on every
  plan change; each departure is logged with a reason: `leave` or `silent`.
- **Where:** `services/coordinator/coordinator_service.py`.

### D41. Clean shutdown on SIGTERM as well as Ctrl+C — applied
- **Where:** `cli/node_command.py`.

## DHT and emulation

### D33. Relay registry for machines without Hivemind — applied
- **What:** with `registry.kind: relay` the coordinator keeps the noticeboard and serves it
  at `/v1/registry/put` and `/v1/registry/get`.
- **Why:** the CI emulation must run on Windows, where Hivemind does not install, and an
  in-memory registry cannot be shared between processes. It is central, so it is used
  only for emulation and CI, never for real multi-machine runs.
- **Where:** `adapters/registry/relay_registry.py`, `api/routes/registry_relay_routes.py`.

### D34. DHT bootstrap addresses written to `data/dht_addresses.txt` — applied
- **Why:** Hivemind peer addresses include a random peer id, so the launcher (or a person)
  needs to read the coordinator's real address after it starts.

### D35. Membership grace period of 10 s — applied
- **Why:** a host that just joined may not be visible in the DHT yet; without a grace
  period it could be declared departed right after joining. A killed host is still
  detected within about 40 s (37 s measured).
- **Where:** `services/coordinator/membership_monitor.py`.

### D36. The scenario's fastest hardware class runs at this machine's real speed — applied
- **Why:** padding can only slow a reply down, so a class meant to be faster than this Mac
  (gpu_24 at 0.4×) cannot be emulated; every one of its requests would be an overrun.
  The launcher divides all speed factors by the fastest one, so speed ratios between
  classes are kept and overruns mean real contention only.
- **Consequence:** absolute speeds in emulation equal this machine's speed for the fastest
  class; the simulator (step 10) uses absolute trace times.
- **Where:** `emulation/swarm_launcher.py`.

### D37. Overrun definition — applied
- An overrun is a request whose real time exceeds `compute_s × speed factor` by more than
  5% plus 0.1 s, where `compute_s` is Ollama's own measure (it excludes time spent waiting
  for the shared Ollama). The tolerance covers HTTP overhead, which is not contention.
- **Where:** `emulation/hardware_emulator.py`.

### D38. Hardware classes in their own file; extra scenario fields — applied
- `configs/hardware_classes.yaml` holds the class table and the reference speed. Scenarios
  can also set `registry_kind`, `model_server`, `embedder`, `network` and file paths, so
  one launcher runs both the real 30-minute scenario and the CI scenario.

### D39. Workload details — applied
- Each question goes to a random online node in its region; if none is online the question
  is recorded as skipped. Questions are drawn from all catalogue examples.
- **Where:** `emulation/swarm_launcher.py`.

### D40. The churn schedule is computed up front from the seed — applied
- **Why:** the same seed gives exactly the same departures and returns, so runs can be
  repeated and compared.
- **Where:** `emulation/churn_controller.py`.

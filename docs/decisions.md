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
| Ollama adapter against a real Ollama | 4 | Ollama + `qwen2-math:1.5b` | `uv run pytest -m ollama` |
| `guthi node` + `guthi ask` with real models | 5 | Ollama + all models, `embed` extra | see README |
| 30-minute emulation with churn, at least one departure and repair, overruns under 5% | 7 | Ollama + all models | `uv run guthi emulate configs/scenarios/emulation_small.yaml` |
| Benchmark traces: every model on 1,200 questions, matching check, combiner traces (about 1 to 2 days unattended) | 8 | Ollama + all models, `embed` extra, internet for Hugging Face | `uv run guthi evaluate traces` |
| Set the default selection rule from the trace report in `configs/node.example.yaml` and how-it-works.md | 8 | the trace report | read `data/reports/traces.md` |
| Experiments and charts (B1, E2, E3 x6, E4 x3, 3 seeds each, 30 min per run: about 16 hours) | 9 | the traces above + Ollama | `uv run guthi evaluate run configs/scenarios/experiments/<name>.yaml`, then `uv run guthi evaluate plot <ids...>` |
| CI green on macOS for PRs #1 and #2 | 1 | a free GitHub macOS runner (jobs were cancelled twice for lack of capacity; PR #3, which contains the same code, passed on macOS) | re-run the job |

---

## Decisions taken on 2026-11-18 (open questions resolved by judgement)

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

# Thesis plan (draft, 2026-11-23)

## The thesis in one line

**Guthi runs "a team of small expert models", shown centrally by Avengers and
Mixture-of-Agents to rival a large model, as a peer-to-peer swarm of ordinary laptops, and
measures how much of that accuracy survives real P2P constraints, while answering far faster
than systems that split one big model across machines (Petals, BloomBee).**

The accuracy method is borrowed from published work. The contribution is making it work
peer-to-peer (placement, discovery, deadlines, churn, repair) and the research on top of it.

## Where we are now

**Working and tested**
- The full system: one program per node with client, host and coordinator roles; Hivemind
  DHT; placement, routing, combining, departure detection and repair; HTTP API and CLI.
- Emulation on one Mac: 12 real nodes with churn; questions reach the right experts,
  answers are combined, 20 repairs (`docs/results/2026-11-21-emulation-single-mac.md`).
- Evaluation pipeline: benchmarks, traces, combiner recording, trace report, SimPy simulator
  (500 peers for 1 hour in about 25 s), validation report, charts.
- Pilot traces on 90 questions (40 minutes): the whole pipeline works end to end.

**What the pilot showed**
- The best single model (`qwen3:4b-instruct`) scored 80 / 95 / 95% (general / math /
  medical); the team scored 75 / 90 / 85%. The team lost because its members were the
  *smallest* models (qwen3:1.7b as general), so even "at least one expert right" stayed
  below the 4B model.
- With stronger members (4B general + specialists), the same data gives a ceiling of
  85 / 100 / 100%, above the best single model; a good combiner is needed to reach it
  (simple majority voting loses).
- Pilot numbers are rough (20 test questions per set: about ±20 points).

## Related work and what we take from it

| Work | Idea | What Guthi takes |
| --- | --- | --- |
| [The Avengers](https://arxiv.org/html/2505.19797v3) (AAAI-26) | Cluster questions by embedding, measure each model's accuracy per cluster, send each question to the best few models | **How to choose the experts** for a question |
| [Mixture-of-Agents](https://arxiv.org/html/2406.04692v1) (ICLR 2025) | Several models answer; an aggregator model merges their answers | **How to merge** the answers: our combiner |
| [Petals](https://arxiv.org/html/2312.08361), [BloomBee](https://arxiv.org/pdf/2604.21072) | Split one big model by layers across GPUs | The **speed comparison**: every token crosses the network there; one round trip per answer here |
| IR3DE (Gensyn) | Training-free embedding router | An extra routing baseline |

### Why Avengers for routing
- **No training** (our design rules out model training): only embeddings and measured accuracy.
- **Uses what we already have:** MiniLM embeddings and the step 8 calibration traces.
- **Asks only 2 to 3 models per question,** which suits P2P (each extra host adds delay,
  load and risk).
- **Shown with small open models** (about 7B each, beating GPT-4.1 on 10 of 15 datasets).
- Not Mixture-of-Agents for routing: every model answers every question in several rounds,
  far too costly for laptops; we use only its aggregator idea. Not trained routers
  (RouteLLM): need training. Not voting/self-consistency: needs many answers per question.

### What adopting Avengers-style routing changes
- **New routing profile (offline):** cluster the calibration questions (20 to 50 clusters)
  and record each model's accuracy per cluster from the traces; saved in
  `catalogue/routing/` by `guthi skills build`.
- **New `AccuracyRouter` (domain):** nearest cluster, then the top 2 to 3 **models** (not
  only types) by measured accuracy; if one is unreachable in time, take the next best.
- **Setting `routing.method: similarity | accuracy`,** so the current and new routing can be
  compared.
- **Trace report, simulator and combiner traces use the same router,** which also fixes the
  combiner mismatch (combiner recorded on the models actually used).
- **Unchanged:** placement, DHT, churn, repair, the combiner itself.
- Until a profile exists, routing falls back to the current similarity method.

## Part 1: implementation and measurement (next)

Detailed plan for steps 1 to 3 (model pool, question areas, code changes): `docs/plan-avengers-adoption.md`.

| # | Step | Shows | Time |
| --- | --- | --- | --- |
| 1 | Avengers-style routing; strongest model that fits as team members; combiner recorded on placed models | Accuracy from the published method | about 1 day of code |
| 2 | Big-model baseline `qwen3:14b` traced on the same questions | The fair target to beat | + 2 to 3 h |
| 3 | Full traces: 1,200 questions, all models, overnight | Results to about ±5 points | about 12 h |
| 4 | Centralised result: team vs one small model vs one big model (traces) | The published gain reproduced (or its limits) with laptop-sized models | minutes |
| 5 | P2P result: simulator sweeps (churn, deadline, network, placement, 50 to 500 peers) and validation against emulation | How much of the gain survives P2P | a few hours |
| 6 | Speed vs Petals / BloomBee | Latency per answer | open (see below) |

**Open decision for step 6:** (a) run Petals or BloomBee locally with a small model for a
like-for-like measurement (stronger), or (b) use their published numbers and our latency
model, clearly labelled (quicker).

## Part 2: research contribution (choose 1 to 2)

Problems the central papers do not have, because every model is always available to them:

1. **Accuracy-aware (coverage) placement**, recommended. Which models to place on which
   laptops so every region can reach a team likely to be right: use skill profiles from the
   traces to place models that cover each other's mistakes. Compare with gap filling and
   random placement at scale. The hooks exist (`CoveragePolicy`, skill profiles).
2. **Availability-aware routing.** Choose experts by expected accuracy × chance of answering
   before the deadline (the best expert may be far, busy or offline): Avengers routing
   extended to P2P.
3. **Robustness to churn.** How many copies of each expert, and where, keep accuracy at
   20 to 40% offline; includes the combiner-scaling finding (F1 in `docs/decisions.md`).
4. **Combining under a deadline.** Pick vs synthesise, early stopping when experts agree,
   answer time vs accuracy.

## Thesis structure (draft)

1. Introduction: community-owned AI on ordinary computers.
2. Background: splitting one big model (Petals, BloomBee) vs teams of models (Avengers,
   Mixture-of-Agents).
3. Design of Guthi: roles, DHT, placement, routing, combining, repair.
4. Implementation: system, emulation, simulator, evaluation pipeline.
5. Evaluation: centralised accuracy; P2P accuracy and latency under churn and deadlines;
   speed vs Petals; simulator validation.
6. Research contribution: the chosen topic vs baselines.
7. Limitations and future work: open-ended answers (no automatic correctness yet), NAT
   traversal, trust and privacy, incentives.

## Known limitations to state

- Accuracy is measured only on questions with a number or option answer; open-ended answer
  quality is not tested yet (a small judged sample could be added).
- Emulation on one Mac shares one GPU, so its timing is pessimistic under load; scale and
  timing come from the simulator, validated against a light emulation.
- One coordinator, kept in memory: a restart forgets the swarm until hosts rejoin.

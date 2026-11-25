# Simulation: accuracy routing on 500 peers (2026-11-25)

Scenario `configs/scenarios/simulation_accuracy_routing.yaml` (D73): 500 simulated peers in 4
regions, churn (about 20 min online, 5 min offline), 2 questions/s for 1 hour, 3 seeds, deadline
20 s. No models ran: placement, routing, host choice, agreement and deadlines ran with Guthi's
code; the answers were replayed from `data/traces`. Run folder:
`data/simulations/20261125-114441-simulation_accuracy_routing`.

## Headline

| | Accuracy (600 test questions) |
| --- | --- |
| Ideal team (every model always available), batch 2 | 77.8% |
| Best single small model, ideal | 77.7% |
| **Swarm, simulated (3 seeds)** | **69.3% ± 0.8** |

Speed: median 10.7 s, 95th percentile 18.1 s; 8.4% of questions missed the 20 s deadline.
Every question reached the swarm (none skipped).

**The swarm loses 8.5 points against the ideal team.**

## What happened to the questions

| How the answer was made | Share | Accuracy |
| --- | --- | --- |
| Both experts answered and agreed | 26% | 85.8% |
| Only 1 of the 2 experts answered in time | 40% | 68.5% |
| They disagreed, the combiner did not answer in time (best-ranked answer used) | 23% | 66.4% |
| They disagreed, the combiner answered | 6% | 82.0% |
| No answer in time | 6% | 0% |

## Why: three causes

1. **Placement never runs the best model as an expert.** Placement picks the *largest*
   variant that fits a host, not the most accurate one. By the fit check, the general type
   becomes `qwen2.5:7b` on Macs and GPUs and `qwen3:1.7b` on CPU laptops; `qwen3:4b-instruct`
   (the most accurate model, 80% in calibration) is placed only as a combiner. So most teams
   are not the ideal ones: about 55% of questions (`missing_type_share`) were missing a model of
   their ideal team, and medgemma was asked far more often than in the ideal run.
2. **Slow hosts miss the time.** In 40% of questions only one of the two experts answered in
   time. `qwen3:1.7b` on a CPU laptop needs about 14 s for an average answer, exactly the expert
   time budget, so longer answers arrive too late.
3. **The combiner rarely finishes.** It was asked about 8,900 times and answered about 1,900
   (21%); its 6 s reserve is too short for the hosts it runs on. When it did answer, 86% of the
   results had to be assumed, because the team (for example `qwen2.5:7b` + `medgemma:4b`) was not
   one of the teams recorded in the traces. This affects only 6% of questions.

Placement also changed often (about 2,750 plan changes per hour, with 14 repairs), as nodes
came and went.

## What this means

- The ideal routing result (D69) does not carry over to the swarm by itself; **placement must
  know which models are accurate**, not only which fit. This is the accuracy-aware placement
  research direction in `docs/thesis-plan.md`, now with a measured cost: up to 8.5 points.
- Host choice should leave margin for slow hosts (or ask a third host), and on a disagreement
  without a combiner the cascade (asking a third expert) is a better fallback than trusting
  the best-ranked answer.
- Next checks (each a single cheap simulation): place the most accurate variant that fits;
  give the combiner a longer reserve; then compare again with the 77.8% ideal.

## Second run: team-coverage placement (D74)

Same scenario with `placement.policy: team_coverage`
(`configs/scenarios/simulation_team_coverage.yaml`, run folder
`data/simulations/20261125-155659-simulation_team_coverage`), 3 seeds.

| | Gap filling | Team coverage | Ideal |
| --- | --- | --- | --- |
| **Accuracy** | 69.3% | **70.5% ± 0.7** | 77.8% |
| Questions missing a model of their ideal team | 55% | **0.3%** | 0% |
| Both experts answered and agreed | 26% | **48%** (91% right) | 74% |
| Only 1 expert answered in time | 40% | 23% (70% right) | 0% |
| Disagreed, combiner answered | 6% | 16% (53% right) | 26% (about 50% right) |
| Disagreed, no combiner answer | 23% | 4% | 0% |
| No answer in time | 6% | 8% | 0% |
| Combiner outcome assumed | 85% | 23% | 0% |
| Median / 95th percentile time | 10.7 / 18.1 s | 11.8 / 18.1 s | |
| Missed the 20 s deadline | 8.4% | 11.1% | |

**Placement is fixed:** the router now gets its ideal team for almost every question, twice
as many questions are settled by agreement, and the combiner is reached and recorded far more
often. The combiner's 53% on disagreements matches the ideal run (about 50%: these are the
hard questions).

**Accuracy moved only 1.2 points because the loss is now time, not placement.** In 31% of
questions an expert did not answer in time (23% one answer only, 8% none). The reason is in
the recorded answer times on the Mac the traces were made on:

| Model | Median answer time | 90th percentile | Over 14 s on a Mac |
| --- | --- | --- | --- |
| qwen3:4b-instruct | 7.6 s (255 tokens) | 21.3 s | 20% |
| qwen2.5:7b | 8.1 s (158 tokens) | 15.2 s | 14% |
| medgemma:4b | 2.2 s (68 tokens) | 7.4 s | 3% |

The most accurate model is also the most verbose: one in five of its answers needs more than
the 14 s expert budget, plus network delay and queueing. The fit check plans for an average
answer (250 tokens), so placement is right on average but the long answers miss the deadline.

**Next levers (each one simulation, no models):** a longer deadline (25 to 30 s), prefer
faster hosts (GPUs) for the verbose models, or cap answer length; and the cascade on
disagreements.

## Third run: team coverage with a 30 s deadline (D75)

Run folder `data/simulations/20261125-160118-simulation_team_coverage_deadline_30`, 3 seeds.

| | Team coverage, 20 s | **Team coverage, 30 s** | Ideal |
| --- | --- | --- | --- |
| **Accuracy** | 70.5% | **76.4% ± 0.7** | 77.8% |
| Both experts answered and agreed | 48% | **62%** (90% right) | 74% |
| Only 1 expert answered in time | 23% | 7% | 0% |
| Disagreed, combiner answered | 16% | 25% (53% right) | 26% (about 50% right) |
| No answer in time | 8% | 1% | 0% |
| Median / 95th / 99th percentile time | 11.8 / 18.1 / – s | 12.2 / 26.4 / 33.8 s | |
| Missed the deadline | 11.1% | 3.7% | |

By area: Math 94.5%, Knowledge 74.3%, Logic 69.6%, Medical 67.2%.

**The swarm now reaches the ideal team within 1.4 points.** Placement (D74) and enough time
together close almost the whole gap from 69.3%. The cost is the slow tail: the median answer
barely changes (12.2 s), but the slowest 5% now take up to 26 s.

**What remains is the combiner, not the swarm.** The ideal team itself only ties the best
single model (77.8% vs 77.7%), because the combiner is right on about half of the
disagreements, in the ideal run and in the swarm alike. The cascade (a third expert and a
majority on disagreement) reached 79.5% on the recorded answers and is the next step.

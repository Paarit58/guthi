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

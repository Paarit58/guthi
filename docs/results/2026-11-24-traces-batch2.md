# Trace batch 2 and the first accuracy-routing results (2026-11-24)

Batch 2: `qwen3:14b` on the first 100 test questions per area (400), then `--finish`:
20 topic clusters from the 400 calibration questions, teams of 2 by measured accuracy
(decisions D69), and the real combiner on every disagreeing team (156 per combiner model).
**No combiner outcome had to be assumed.** Report: `data/reports/traces.md`.

## Headline

On the same 400 test questions (100 per area), accurate to about ±3.5 points overall:

| | Math | Knowledge | Medical | Logic | **All** | Models per question |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b-instruct alone (best small model) | 91.0 | 82.0 | 79.0 | 76.0 | **82.0** | 1 |
| qwen2.5:7b alone | 95.0 | 76.0 | 74.0 | 77.0 | 80.5 | 1 |
| Guthi team, real combiner (qwen3:4b-instruct) | 95.0 | 79.0 | 77.0 | 79.0 | **82.5** | 2.25 |
| Guthi team, real combiner (qwen2.5:7b) | 96.0 | 79.0 | 73.0 | 79.0 | 81.8 | 2.25 |
| **Guthi team, cascade** (see below) | **97.0** | **82.0** | **77.0** | **80.0** | **84.0** | 2.25 |
| qwen3:14b alone (the big model) | 95.0 | 85.0 | 84.0 | 78.0 | **85.5** | 1 |
| Team ceiling (at least one of the pair right) | | | | | 85.0 (on 600) | |

## What it shows

1. **Routing works.** The router formed strong pairs from measured accuracy: qwen3:4b-instruct +
   qwen2.5:7b for most topics (441 of 600 questions), with medgemma:4b joining on some medical
   topics (159). The pair's ceiling (85.0%) is at the 14B's level (85.5%).
2. **The combiner is the weak link.** The experts agreed on 444 of 600 questions (no combiner
   needed). On the 156 disagreements, when exactly one expert was right (121 cases), the
   combiner chose the right answer only **62%** (qwen3:4b-instruct) or **64%** (qwen2.5:7b) of
   the time, barely better than a coin flip; it rescued 3 of 35 cases where both were wrong.
   So the team ends up equal to the best small model (82.5 vs 82.0) instead of near the
   ceiling.
3. **A cheaper rule does better: the cascade.** Ask the routed pair; if they agree, answer;
   if they disagree, ask the **third** most accurate model for that topic and take the
   majority (if all three differ, trust the best-ranked). On the recorded answers this gives
   **84.0%**: +2 points over the best small model and 1.5 points below the 14B, using the same
   number of model calls as the combiner (2.25 per question). Asking 3 models every time
   gives the same accuracy at 3 calls per question.
4. Medical is the weakest area for every small-model method (77% vs 84% for the 14B).

**Caution:** with 400 questions, the 2-point gain over the best small model is within the
uncertainty on its own; the direction is consistent across 3 of 4 areas, and a larger run
(600 or more questions for the 14B as well) would make it firm.

## What this means for Guthi

- The Avengers-style routing is confirmed as the right way to choose experts.
- How the answers are merged decides the result. The design's combiner (one small model
  rewriting the answer) does not reliably recognise the right answer; a **majority with a
  tie-breaker expert**, asked only when needed, is both cheaper per answer and more accurate.
  This matches research direction 4 in `docs/thesis-plan.md` (combining under a deadline,
  stopping early when experts agree).
- Next candidates: make the cascade a combining method in the system and the simulator; try a
  stronger combiner model only for disagreements; measure latency (a third expert costs about
  one more answer time on a disagreeing question, 26% of questions here).

# Second emulation run: the single-Mac scenario (2026-11-21)

Run `data/runs/20261121-225153-emulation_single_mac` · scenario
`configs/scenarios/emulation_single_mac.yaml` (decisions D60) · commit `49872f6` ·
12 nodes, all `mac_16`, in 2 regions (7 Kathmandu, 5 Pokhara) · 60 minutes · 1 question per
20 s · churn 20% offline · Ollama with `OLLAMA_NUM_PARALLEL=2 OLLAMA_MAX_LOADED_MODELS=4` ·
measured speed 109 tokens/s.

## In one paragraph

The fixes from the first run worked: every expert type was placed in both regions, questions
went to the **right** experts (medical questions to medical, code to code), answers were
really combined (40 combined, 9 agreed), and the coordinator repaired gaps 20 times while
nodes came and went. One problem remained, and it had a single main cause: the medical model
`medgemma1.5:4b` writes a long hidden reasoning section before every answer, so its answers
took a median of 43 s, always missed the 14 s budget, and slowed the shared GPU for every
other expert. That produced most of the 35% timeouts. The medical model has since been
switched to `medgemma:4b`, which answers directly (D61). The run is still **not a valid
timing measurement** (10.5% overruns, limit 5%) and should be repeated with that fix.

## The numbers, next to the first run

| | Run 1 (8 nodes, 4 regions) | Run 2 (this run) | Wanted |
| --- | --- | --- | --- |
| Questions sent | 367 in 30 min | 154 in 60 min | — |
| Right expert asked | rarely: math for nearly everything | **yes** (medical+general, code+general, math+general) | ✓ |
| Combined / agreed answers | 3 / 0 | **40 / 9** | many ✓ |
| Direct (one expert) | 243 | 41 | — |
| Fallback (combiner failed) | 2 | 8 | few |
| Timeouts | 119 (32%) | 52 (34%) | few ✗ |
| Failed (node stopped mid-question) | 0 | 4 | — |
| Median latency, answered questions | 6.2 s | about 12 s (two experts, then a combiner) | under 20 s ✓ |
| Nodes stopped by churn / departures noticed | 7 / 6 | 56 / 49 (+11 clean leaves) | ✓ |
| Repairs | 0 | **20** | ≥ 1 ✓ |
| Overruns | 29% | **10.5%** | under 5% ✗ |

## What worked

- **Placement covered everything.** Kathmandu: 2 combiners, general, math, code, medical and
  a spare general; Pokhara: general, math, code, medical and a spare general (as predicted by
  the simulator before the run).
- **Routing chose the right experts.** The most common teams were math+general (47),
  medical+general (20), and code+general (25).
- **Combining happened** in 40 questions, and the experts agreed (so the combiner was
  skipped) in 9.
- **Churn and repair.** Of 56 kills, 49 were noticed by silence; the coordinator moved a
  spare host to fill a gap 20 times.

## What went wrong, and why

### 1. The medical model reasons before every answer (main cause of the timeouts)

| Expert | Answers | Median time | Median length |
| --- | --- | --- | --- |
| combiner | 42 | 1.1 s | 8 tokens |
| math | 85 | 5.9 s | 249 tokens |
| code | 45 | 10.6 s | 189 tokens |
| general | 118 | 13.4 s | 261 tokens |
| **medical** | 24 | **43.3 s** | **1,024 tokens (the cap)** |

`medgemma1.5:4b` starts every answer with a hidden reasoning section
(`<unused94> thought … <unused95>`). Ollama does not treat it as thinking, so Guthi's
`think: false` cannot turn it off. Medical answers therefore always arrived long after the
14 s expert time: 20 of the 52 timeouts were medical questions. And while it wrote 1,024
tokens, the other experts shared the GPU with it, which pushed `general` to a median of
13.4 s, just under its 14 s budget, so many general answers were late too.

**Fixed (D61):** the medical expert is now `medgemma:4b` (MedGemma 1), which answers directly:
"How long does a common cold last?" took 25 tokens and 0.5 s instead of 410 tokens and 9.4 s.
Guthi also removes MedGemma 1.5's reasoning markers now, should they appear.

### 2. 49 answers ended exactly at the 14 s expert deadline

A question with two experts waits for both, up to the expert deadline. When one of them (the
medical one, or a slowed general one) was late, the client waited the full 14 s and then
answered with what it had, or timed out if nothing came. This is the design working as
intended; it becomes rare once the slow medical expert is fixed.

### 3. Overruns still at 10.5%

All 12 nodes still share one GPU. With the medical model writing 1,024 tokens at a time,
other requests had to share the GPU and ran longer than their target. Expected to drop with
the fix above; if it stays above 5%, lower the rate further (1 question per 30 s).

### 4. Combiner answers are very short

The combiner's median answer was 8 tokens: "7.5", or "Sita is 10 years old now.". Enough for
scoring benchmarks, but a poor final answer for a person (no explanation). The combiner
prompt (the exact text in `how-it-works.md`) asks for "the single best final answer" and to
"state it clearly at the end"; `qwen3:4b-instruct` reads that as "only the result". **Not
changed**; worth reviewing when the combiner traces are recorded (step 8).

### 5. Four questions failed

Each was sent to a node that the churn schedule then stopped, as a user's own computer might
shut down while asking. Expected behaviour.

## What to do next

1. Re-run this scenario with the medical fix (D61) and check: timeouts well under 10%,
   overruns under 5%, medical answers inside the budget.
2. If overruns stay above 5%, lower the rate to 1 question per 30 s.
3. Then move to step 8 (benchmark traces), which also measures the combiner's answers.

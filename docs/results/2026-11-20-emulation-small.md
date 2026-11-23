# First real emulation run: results and analysis (2026-11-20)

Run `data/runs/20261120-091933-emulation_small` · scenario `configs/scenarios/emulation_small.yaml`
· commit `6800d0e` · 8 nodes on one Mac (24 GB, Apple Silicon), real Ollama, real Hivemind DHT,
30 minutes, 1 question every 5 s on average, churn on.

## In one paragraph

The machinery works: 8 separate nodes found each other through the DHT, the coordinator
placed experts, every one of 367 questions got a reply (median 6.1 s), and the coordinator
noticed 6 of the 7 killed nodes by their silence. But the **answers were mostly not what
Guthi is meant to give**. Medical and code questions were answered by the math model,
a third of all questions timed out, and almost nothing was combined (3 of 367). The run also
**does not count as a valid measurement**: 29% of model requests were slowed by the one
shared Ollama (the limit is 5%). The causes are a few concrete rules and settings, listed
below with fixes. None of them is a dead end.

## The numbers

| | Result | What we wanted |
| --- | --- | --- |
| Questions sent / got a reply | 367 / 367 | all |
| Answer methods | direct 243 · **timeout 119** · combined 3 · fallback 2 | few timeouts, many combined or agreed |
| Latency (answers that were not timeouts) | median 6.2 s, 95% under 12.8 s | under 20 s ✓ |
| Nodes killed / restarted | 7 / 6 | some churn ✓ |
| Departures noticed by silence | 6 of 7 (the 7th was killed 2 min before the end) | ✓ |
| Repairs (an expert moved to fill a gap) | **0** | at least 1 |
| Overruns (shared Ollama too slow for a node's target) | **29%** | under 5% |
| Your Mac's measured speed | 112 tokens/s on the 1 GB math model | — |

## What worked

- **Peer-to-peer plumbing.** Eight processes, each with its own Hivemind DHT peer, found each
  other through the coordinator's bootstrap address and kept their entries fresh.
- **Placement and roles.** The two CPU laptops correctly stayed client-only (too slow for any
  model); the coordinator also hosted. Every rejoining node got an expert again within 1 to 2 s.
- **Departure detection.** Six silent departures were noticed, typically 30 to 40 s after the
  kill, as designed.
- **Speed when an expert answers.** A math answer took a median of 6.5 s for about 285 tokens.

## What went wrong, and why

### 1. Medical and code questions were answered by the math model (most important)

285 of 367 questions were asked to the math expert only, including questions like
*"How do I care for a wound with stitches?"* and *"What is the time complexity of binary
search?"*.

Why, step by step:
1. **No code or medical expert was hosted anywhere.** There were 6 hosts spread over 4
   regions. The placement rule fills each region in catalogue order, so with 1 or 2 hosts
   per region only `general` and `math` were placed (plus 1 combiner in Frankfurt).
2. **`general` was usually "too slow" to choose.** On a `mac_16` node the general model
   (`qwen3:4b-instruct`) takes about 16 s for a typical answer, more than the 14 s expert
   budget. It passed the placement fit check only barely (13.9 s on an estimate); once hosts
   measured their real speed, routing skipped them. Only 16 questions got a general answer.
3. **The replacement rule fills the gap with any expert that has a host.** When the chosen
   types have no host in time, the client adds "the next best-scoring type that has a host":
   that was always math, however unrelated the question.

So the system preferred *a fast answer from the wrong expert* over *no answer*. For a medical
question that is worse than useless.

### 2. A third of the questions timed out (119)

- **62 × "No expert available right now":** at those moments both math hosts were offline
  (churn) and every general host was over budget, so no expert at all could be reached.
- **57 × "No answer in time":** the expert was asked but did not reply within the budget,
  mostly because all 8 virtual nodes share **one Ollama that answers one request at a
  time**. At 1 question per 5 s, with general answers taking about 12 s of real compute,
  that single Ollama was busy most of the time, so requests queued and missed deadlines.

### 3. The run is not a valid measurement (29% overruns)

Same root cause: one shared Ollama for 8 nodes. Node `n06` (a "fast GPU" in Delhi) overran
63 of 151 requests: it is meant to answer *faster* than the Mac, but it had to wait in the
same queue as everyone else. The scenario's question rate is too high for one Mac.

### 4. Almost no combining (3 of 367)

- **Only one combiner existed, and it churned.** The rule wants 2. A combiner must answer
  within the 6 s reserve; with the speed scaling explained below, only the `gpu_24` node
  (Frankfurt) was fast enough, and that node went offline twice.
- Mostly **only one expert answered**, so there was nothing to combine (method `direct`).

### 5. Every node was slowed 2.5× by the scenario's fastest class

Emulation can only slow nodes down, so the scenario's fastest class (`gpu_24`, speed factor
0.4) runs at the Mac's real speed and every other class is slowed relative to it. That makes
a `mac_16` node 2.5× slower than your actual Mac, which is what pushed `general` over the
budget (cause 1.2) and kept combiners off every node but one (cause 4).

### 6. No repair could happen (0 repairs)

Repair moves an expert only when the departed host held its region's **only copy**, and only
onto a host whose own expert has **another copy in that region** (otherwise moving it opens
a new gap). With 1 or 2 hosts per region, every host was the only copy of its type, so the
rule found no candidate every time. This is the rule working as designed; the swarm was
simply too small to show it.

## How this compares with Petals and BloomBee

| | Petals | BloomBee | Guthi |
| --- | --- | --- | --- |
| Idea | One very large model (e.g. Llama 2 70B, BLOOM 176B) split **by layers** across volunteer GPUs; every token passes through a chain of servers | Builds on Petals; optimises the communication between those servers (layer assignment, micro-batching, offloading, activation compression) | Many **small whole models**, each on one computer; a question goes to a few matching experts in parallel; a combiner merges their answers |
| What limits speed | Network round-trips **per token** through the chain | Same chain; designed for offline throughput, not interactive latency | One round-trip **per answer**, plus each small model's speed |
| Hardware needed per peer | A GPU holding a slice of the big model | Worker GPUs | Any laptop that fits a 1 to 5 GB model |
| Answer quality | Of the big model (high) | Of the big model (high) | Of small experts + combining: **not measured yet** (step 8) |
| If a peer leaves | The chain is rerouted around it | Similar | Another host of the same type is used; the coordinator repairs gaps |
| Measured here | — | Reported: up to 1.76× throughput and 43% lower latency than Petals and Helix | 6.2 s median per answer on one Mac |

Our earlier estimate for Petals running a 70B model was about 170 s for a 500-token answer
(per-token network hops). Guthi answered in about 6 s. **But that comparison is only fair
once Guthi's accuracy is known**: a fast answer from the wrong expert (gap 1) is not a win.
Guthi's case for the thesis is: *a team of small experts, chosen per question, answers
interactively on ordinary laptops, at an accuracy close enough to a big model*. Today the
first half is shown; the second half needs the fixes below and then step 8's benchmarks.

## What to focus on, in order

| # | Fix | Why | Kind of change |
| --- | --- | --- | --- |
| 1 | **Never replace a chosen expert with an unrelated one.** Only add a replacement whose match score is close to the best (for example at least 0.6 × the best), with `general` first; otherwise answer with what is relevant, or say no expert is available | Gap 1: medical questions must not go to the math model | Routing rule (design change) |
| 2 | **Leave headroom in the fit check.** A model fits only if a typical answer takes at most about 70% of the budget, so a host is not placed on the edge; that puts `qwen3:1.7b` (not 4b) on slower hosts | Gap 1.2: `general` passed placement but was always too slow for routing | Placement rule (design change) |
| 3 | **Lower the emulation load** to 1 question per 20 s, and take `gpu_24` out of the small scenario so Mac nodes are not slowed 2.5× | Gaps 2, 3, 5: get overruns under 5% so the run is valid | Scenario settings |
| 4 | **More hosts per region** in the emulation (for example 12 nodes, at least 3 hosts per region) | Gaps 1.1 and 6: let code and medical be placed, and let repair have a candidate | Scenario settings |
| 5 | **Combiners that can actually run.** Count a missing combiner as a gap, and keep it close to the users | Gap 4; also finding F1 in the simulator | Placement rule (design change) |
| 6 | Then run step 8 (benchmark traces) to measure **accuracy** | The comparison with Petals needs it | Next step |

Fixes 3 and 4 are settings only. Fixes 1, 2 and 5 change rules in `docs/design/` and need
your agreement before the thesis relies on them; they are listed as decisions to review in
`docs/decisions.md`.

Sources for Petals and BloomBee:
[Petals: Distributed Inference and Fine-tuning of LLMs Over The Internet (arXiv 2312.08361)](https://arxiv.org/html/2312.08361) ·
[BloomBee: Distributed Generative Inference of LLM at Internet Scales (arXiv 2604.21072)](https://arxiv.org/pdf/2604.21072) ·
[bloombee on PyPI](https://pypi.org/project/bloombee/)

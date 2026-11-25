# Guthi: How Every Part Works and Why

> Exported from the claude.ai doc (https://claude.ai/artifact/RqpfHRXQs9cFwtmAs1xt7Z) on 2026-11-17. Keep this file and the claude.ai doc in sync when a design decision changes.

Nov 17, 2026 · @Paarit

Guthi (working name) is one program that every computer runs: the coordinator places expert models on capable computers, and each user's own computer matches its question to experts, asks the best hosts in parallel, and has a combiner model write one final answer. This doc explains every rule of the MVP and the reason for it, plus the research layer that later replaces some rules. Numbers are starting defaults.

## The system in one paragraph

Guthi is one program that any computer runs. Computers join a peer-to-peer network through a **bootstrap node**, which is also the **coordinator**. The coordinator decides **which expert model each capable computer hosts**. When someone asks a question, **their own computer** matches it to the right experts, finds the best computers hosting them, asks them all at once, sends their answers to a **combiner** model that writes one final answer, and shows it to the user. The **DHT** is the shared noticeboard where everyone posts who they are and what they host; all real work happens through **direct HTTP calls**.

**Name.** Guthi is a traditional Newar community institution that jointly owns and looks after shared resources, which matches the idea of community-owned AI. Check that the name is free on PyPI and GitHub before fixing it.

**Building blocks**

| Part | Tool | Job |
| --- | --- | --- |
| Node program | Python, FastAPI, httpx | The same program on every computer; holds the logic of all three roles |
| Model server | Ollama | Runs expert models on macOS, Windows or Linux |
| Shared noticeboard | Hivemind DHT | Peer discovery; stores profiles, announcements, plan, stats |
| Question matching | sentence-transformers (all-MiniLM-L6-v2) | Turns questions and expert examples into vectors on CPU |
| Simulation | SimPy | Large-scale experiments with the same logic |

**Expert models for the MVP (all in Ollama)**

| Expert type | Ollama model | Size at 4-bit |
| --- | --- | --- |
| general | `qwen3:1.7b` (small, thinking mode off) or `qwen3:4b-instruct` (larger, non-thinking build) | about 1.4 GB / 2.5 GB |
| math | `qwen2-math:1.5b` | about 0.9 GB |
| code | `qwen2.5-coder:1.5b` or `qwen2.5-coder:3b` | about 1.1 GB / 2 GB |
| medical | `medgemma:4b` (MedGemma 1; the 1.5 build reasons at length before answering, see decisions D61) | about 3.3 GB |
| combiner | `qwen3:4b-instruct`, or `qwen2.5:7b` on a strong peer | about 2.5 GB / 4.7 GB |

Sizes are approximate; check them with `ollama list` after pulling.

## The expert catalogue and expert vectors

The catalogue (`experts.yaml`) is shipped with the program. It lists every **expert type**: what it is good at, which model runs it, how much memory it needs, and about 50 example questions.

```yaml
experts:
  - id: math
    description: "Arithmetic, algebra, word problems, step-by-step calculation"
    role: expert                 # expert | combiner
    variants:                    # same expert, different sizes
      - {ollama: "qwen2-math:1.5b", memory_gb: 1.0}
    examples_file: examples/math.txt      # ~50 typical questions
    avg_answer_tokens: 250                # starting value; updated from real use

  - id: medical
    description: "Diseases, symptoms, medicines, dosage, health advice"
    role: expert
    variants:
      - {ollama: "medgemma:4b", memory_gb: 3.3}
    examples_file: examples/medical.txt
    avg_answer_tokens: 300

  - id: combiner
    description: "Reads several answers and writes the best final answer"
    role: combiner
    variants:
      - {ollama: "qwen3:4b-instruct", memory_gb: 2.5}
      - {ollama: "qwen2.5:7b", memory_gb: 4.7}
```

**Expert vectors.** At startup, every node turns each expert's example questions into embeddings and averages them into one **expert vector**. Questions are later matched against these vectors.

**No fixed domain list.** An expert is defined by its description and examples, not by a global category. A new specialist (dermatology, hair care, Nepali law) just brings its own entry and examples; nothing else changes. Existing work does the same: the Avengers paper groups questions automatically by embedding similarity, and Gensyn's IR3DE matches prompts to experts from embedding statistics and lets experts be added or removed without retraining.

**Why expert types, not peers.** Skills belong to a model, not to the computer running it. 100 peers running the math model are 1 expert type and 100 copies.

**Expert type vs copy**

|  | Expert type | Expert copy |
| --- | --- | --- |
| Example | "math" (`qwen2-math:1.5b`) | math on Peer G in Kathmandu |
| Defined by | Catalogue entry | Host announcement in the DHT |
| Changes when | A new type is added | Peers join, leave or get busy |
| Used for | Matching questions | Choosing which computer to ask |

## The DHT noticeboard

The DHT is a shared noticeboard with no central server. Nodes post their own status and read everyone else's. Every entry **expires** unless refreshed, so dead nodes disappear by themselves.

| Key | Written by | Contains | Refreshed | Expires |
| --- | --- | --- | --- | --- |
| `nodes/<id>` | Every node | HTTP address, region, roles, memory, speed | 10 s | 30 s |
| `experts/<type>/<id>` | Each host | HTTP address, region, model, queue length, current speed | 5 s | 15 s |
| `plan` | Coordinator | Who should host what, with a version number | on change, and every 30 s | 120 s |
| `stats/<id>` | Each client | Questions asked per expert type in the last 5 minutes | 30 s | 90 s |
| `coordinator` | Coordinator | Its HTTP address | 10 s | 30 s |

**Why these timings.** Expiry is three times the refresh interval, so one missed heartbeat does not remove a healthy node, but a dead node disappears within 15 to 30 s. Hosts refresh fastest because queue length changes quickly. The plan lasts longest so a short coordinator outage does not erase it.

**Key names in code.** The names above are the ones all code uses. Inside the registry adapter every key gets the prefix `guthi/<swarm name>/`, so several test swarms on one machine never mix. In Hivemind, `nodes/<id>` is stored as key `nodes` with subkey `<id>`, so reading one key lists every node.

**How addresses are found: buckets vs values.** Two different things are stored:

1. **The DHT's own routing table (buckets).** Each node keeps contact details for only a few peers, grouped by distance (up to about 20 per bucket), roughly 20 × log₂(N) in total, so a few hundred even with a million nodes. It is used only to **find where a key is stored**, in a few hops. Hivemind manages it.
2. **Our data (the values).** Every entry we post **contains the HTTP address**. To reach any host, a node looks up a key (for example `experts/math`), reads the addresses in the values, and calls the host directly.

So nobody needs every peer in their buckets. The coordinator reads host entries from the DHT and keeps a cached list (about 1 KB per host, so 1,000 hosts is about 1 MB).

**At very large scale:** split keys by region (`experts/math/ktm`) so no single key holds everything and clients read only nearby entries, and run one coordinator per region. Not needed for the MVP.

**Client cache.** Each client copies the expert entries it may need into memory every 2 s. Routing reads this local copy, so a question never waits for a DHT lookup.

## Life of the swarm

### A. Start the coordinator

```text
guthi node --coordinator --region ktm
```

It starts the DHT, loads the catalogue, opens its HTTP API and posts its `coordinator` entry. If it has enough memory it can also be a host and a client.

### B. A node joins

```text
guthi node --bootstrap <coordinator address> --region pkr --share yes
```

1. **Joins the DHT** through the bootstrap address; Hivemind builds its buckets.
2. **Measures itself:** free memory, and speed (64 tokens through Ollama, three runs, median).
3. Decides roles: always a client; also a host if `share: yes` and at least one expert fits, in memory and in speed (the fit check in C). **Why:** the owner decides whether to share; the system decides what to host.
4. **Posts its profile** in `nodes/<id>`.
5. If it is a host, it **calls the coordinator directly**: `POST /join` with region, memory and speed.
6. The coordinator **replies with an assignment** (for example "host math, `qwen2-math:1.5b`") and updates `plan` in the DHT.
7. The host **loads the model** in Ollama, then announces `experts/math/<id>` every 5 s.

### C. Placement rule (MVP)

**Goal:** every region has **every expert type at least once**, the swarm has **at least 2 combiners**, and extra copies go where they are asked for most.

When a host joins (region r, free memory m):

1. **Combiners first:** fewer than 2 combiners in the swarm and one fits in m → combiner.
2. **Fill gaps:** otherwise, the first expert type **missing in region r**, in catalogue order, that fits m.
3. **Add copies:** if region r already has every type, for each type compute *(questions for it from region r in the last hour) ÷ (copies in region r + 1)* and pick the highest that fits.
4. **Size:** the **largest variant** of that type that fits m.

*Why:* simple, works from the first node, and guarantees every user has every kind of expert nearby. It is also the **baseline** that research-layer placement must beat.

**What "fits" means (the fit check).** A model fits a host only if both hold:

- **Memory:** the model's size is at most the host's free memory for models.
- **Speed:** the host can write a typical answer within the time it will get. Its speed for that model is estimated from its benchmark speed, scaled down by model size (a model twice as big is assumed about twice as slow) until it has actually run the model. The time it gets is the expert time budget (deadline minus the combiner reserve: 20 − 6 = 14 s) for experts, and the combiner reserve (about 6 s) for combiners.

A host for which nothing fits stays client-only: `/join` returns no assignment. **Why:** without the speed check, slow CPU laptops would be given experts that routing always skips, so the plan would look complete while those experts are useless.

**When a type fits nowhere in a region.** If no host in region r can run an expert type (for example the 3.3 GB medical model in a region of small laptops), the coordinator records it as missing in that region in the plan and fills the next gap instead. Users in r still reach that type in the nearest region that has it, through the normal time estimate (step 4). Experiments report how often this happens.

### C2. Team-coverage placement (with accuracy routing, decision D74)

With accuracy routing (D69) the router asks for specific **models**, not types, so gap filling's "largest variant of each type" can leave out the most accurate model (qwen3:4b-instruct beats the larger qwen2.5:7b). Setting `placement.policy: team_coverage` places by model, using the routing profile (`catalogue/routing/profile.json`):

- **Need of a model:** the share of calibration questions whose cluster team (top `team_size` models) contains it.
- When a host joins (region r):
  1. **Combiners first:** fewer than 2 combiners → the **most accurate** combiner model that fits (overall calibration accuracy), not the largest.
  2. **Coverage:** the most-needed model **missing in region r** that fits.
  3. **Copies:** the fitting model with the highest *need ÷ (copies in r + 1)*; combiners compete with a need of `combiner_calls_per_question` (0.26: the share of disagreeing teams).
  4. **Backups:** a host too weak for every needed model gets a model that is in no team (least copied in r, then most accurate), as the router's fallback.
- **Repair** counts models, not types: a departed model is replaced by the same model even if another model of its type remains in the region.

Without a routing profile a real node falls back to gap filling and logs it. Gap filling stays the default.

### D. Heartbeats

- Hosts refresh `experts/...` every 5 s with their current queue and speed.
- Every node refreshes `nodes/...` every 10 s.
- Clients post `stats` every 30 s.

### E. A host leaves, and the coordinator repairs

1. The laptop closes; its heartbeats stop.
2. After 15 to 30 s its entries **expire**.
3. The coordinator reads the node list every 10 s and sees the host is gone. A normal shutdown calls `POST /leave` and is seen immediately.
4. **Repair rule:** only if that host held the **only copy of an expert type in its region**:
   1. pick another host in that region that passes the fit check (or in the nearest region if none; if no host anywhere fits, record the type as missing),
   2. call it directly with `POST /assign` ("load math"), and update `plan` in the DHT.
5. The new host loads the model and starts announcing. If the direct call fails, the host still sees the change in `plan` within 15 s.

**How the coordinator reaches a host.** Every node runs a small HTTP server, and its address is in its DHT profile and in its `/join` call. The coordinator **pushes** with `POST /assign`; the plan in the DHT is the **pull** safety net that hosts check every 15 s. This works on one machine or a campus network; reaching computers behind home routers is out of scope for the MVP.

**Why no full reshuffle on every join or leave:** loading a model takes seconds to minutes, and volunteers come and go all the time. Reshuffling on every event (thrashing) would keep peers loading instead of serving. Only real gaps are repaired.

## Life of a question

The user's own computer (client role) does all of this. There is no central router, so there is no single point of failure.

### Step 1: Understand the question

Turn the question into a vector (MiniLM, on CPU, a few milliseconds) and compare it with every expert vector. Result: a similarity score per expert type.

*Example:* "Pens cost Rs 15, I buy 12 with 10% off…" → math 0.82, general 0.45, code 0.20, medical 0.10.

*Why embeddings:* fast, needs no training, and works for any number of expert types. Other options exist (a trained router, asking a small model, keywords); embeddings are the best fit for the MVP.

### Step 2: Choose the expert types

- Take every expert type that passes the selection rule, up to 3. The rule is a setting. Default (ratio): a score of at least 0.8 × the best score. Alternative (gap): a score within 0.05 of the best. Which rule is used, and its value, is fixed in step 8 from real scores on the calibration questions, because MiniLM scores often sit close together and a pure ratio might then keep 3 types almost every time.
- If fewer than 2 were chosen, **add general** as a second opinion.

*Example 1:* only math passes (0.82 × 0.8 = 0.66), so add general → **math + general**. *Example 2:* "Hair loss with an itchy scalp" → dermatology 0.81, hair care 0.78 → **both specialists**.

*Why several:* real questions often touch more than one specialty, and the combiner can merge the useful parts of each. *Why at most 3:* each extra expert adds compute.

### Step 3: Find who hosts them

Read the local copy of the DHT. *Example:* `experts/math/*` → Peer E (ktm, queue 0, 50 tokens/s), Peer C (del, queue 2, 80 tokens/s); `experts/general/*` → Peer D (ktm, queue 1), Peer A (pkr, queue 0).

### Step 4: Pick the best host for each type

```latex
\text{estimated time} = \text{network delay} + (\text{queue} + 1) \times \frac{\text{typical answer length}}{\text{speed}}
```

| Input | Comes from |
| --- | --- |
| Network delay | **The client measures it**: running average of its own request times to that host (in emulation, the region delay table) |
| Queue length, speed | **The host reports them** in its 5-second heartbeat |
| Typical answer length | **The catalogue** (`avg_answer_tokens`), updated from real answers |

- Skip hosts whose estimate exceeds the expert time budget (deadline minus the combiner reserve: 20 − 6 = 14 s).
- Skip hosts that failed this client in the last 30 s (penalty box).
- Simpler fallback: the client also remembers how long each host actually took recently.

*Example:* math on E: 0.01 + 1 × (250 ÷ 50) ≈ **5.0 s**; math on C: 0.05 + 3 × (250 ÷ 80) ≈ **9.4 s** → choose E.

**If a chosen type has no host in time.** If no host of a chosen type can answer within the budget in any region, drop that type. If fewer than 2 types remain, add the next best-scoring type that has a host in time (general first). If no expert can be reached at all, reply "No expert available right now" at once rather than waiting for the deadline.

### Step 5: Ask all chosen hosts at once

Parallel HTTP calls: `POST /generate` with the question, the expert type and the deadline.

### Step 6: Each host answers

1. Expert not loaded (plan just changed) → reply "unavailable".
2. Otherwise put the request in that expert's queue (1 to 2 at a time).
3. When its turn comes: if it **cannot finish before the deadline**, drop it. *Why:* a late answer is wasted work that delays other people.
4. Otherwise build the prompt, call Ollama, and stop when the model naturally ends or reaches **one generous safety cap** (about 1,024 tokens). *Why one cap:* per-topic limits are arbitrary; the cap only stops runaway loops, and the deadline is the real limit.
5. Send the answer **back on the same connection** to the client.

### Step 7: Collect and combine

See the next section.

### Step 8: Return to the user

Every step is an ordinary HTTP request and reply, so every answer returns on the connection the client opened. **No one has to look up where the client is.**

## Combining

**Time budget.** Default deadline 20 s, configurable. Synthesis needs time to write, so it is longer than a vote-only system. The client reserves the last part for the combiner, about 6 s, estimated the same way as step 4.

**The client's rules, in order**

1. **Collect** answers until all have arrived, or the expert time is used up.
2. **No answers** → return "No answer in time".
3. **Only one answer** → return it directly, no combiner.
4. **All answers agree** → return the best-matching expert's answer and skip the combiner. "Agree" means the same final number or option for short answers, or very similar meaning (embedding similarity above 0.9) for long ones. *Why:* when they agree, combining only adds time.
5. **Otherwise** → send the question and all answers to the **nearest, least busy combiner**, chosen like step 4.
6. **Combiner too slow or fails** → return the answer of the expert with the highest match score.

**The combiner prompt (synthesis)**

```text
System:
You are given a user's question and answers from several specialist assistants.
Write the single best final answer to the question.
- Keep information that is correct and useful; ignore anything wrong or irrelevant.
- If the answers disagree, check their reasoning and decide which is correct.
  Do not blend conflicting claims.
- Do not mention the assistants or that there were several answers.
- If the question asks for a number or an option, state it clearly at the end.

User:
Question: {question}

Answer from the {expert_1} expert:
{answer_1}

Answer from the {expert_2} expert:
{answer_2}

Write the final answer.
```

**Why synthesis rather than picking one answer.** Synthesis can merge the useful parts of several specialists (skin and hair, math and general). Picking is faster but cannot merge. Picking stays available as a fast fallback when little time is left, and comparing pick against synthesize over P2P is a research experiment.

**Why the client sends answers to the combiner, not the hosts.** The client already knows the question, the team, the deadline and itself. If hosts sent directly, the combiner would need extra coordination to know how many answers to expect and who asked. Hosts sending directly could later save one network hop.

**Measuring accuracy.** For benchmark questions with short answers (a number, a letter), the final text is scored by extracting its last number, or the letter after "Answer:" (else the last standalone A to D); for free-form questions, quality is judged separately.

**Measuring the combiner honestly.** It is tempting to assume the combiner is right whenever at least one expert was right, but that treats it as perfect and inflates the results. So in step 8 the real combiner is run on the recorded expert answers wherever they disagree, and those real results are what the simulator replays. Any question without a recorded combiner result is marked as assumed, and results report accuracy with and without those questions, plus the gap between the real combiner and the "at least one expert right" upper bound.

## Who knows what

| Who | Knows | From |
| --- | --- | --- |
| Every node | The catalogue and the expert vectors | The shipped file, embedded at startup |
| Every node | Who is online, what they host, their queue and speed | The DHT, cached every 2 to 10 s |
| Coordinator | All hosts, the plan, demand per region | The DHT, plus `/join` and `/leave` calls |
| Each client | Network delay to each host, recent failures | Its own measurements |
| Each host | Its own queue and speed | Itself; it posts them to the DHT |

The DHT is the shared memory: every node can read everything, each node writes only its own entries, and the coordinator is the only writer of the plan.

## MVP now vs research layer later

The MVP is the working system and the **baseline**. The research layer is what the thesis must show improves it.

| Part | MVP (concrete, now) | Research layer (later) |
| --- | --- | --- |
| Placement | Fill gaps per region, then copies by demand | **Coverage-aware**: choose experts that cover each other's mistakes, using skill profiles and reliability |
| Matching questions | Embedding similarity to expert examples | Skill-weighted matching, or a trained router |
| Host choice | Fastest estimated host | Also weigh reliability and load across the swarm |
| Combining | Synthesis, skip-if-agree, fallbacks | Measure pick vs synthesize; agreement-based early stopping |
| Skill profiles | Not needed | Measured once per expert type on a small question set; stored in the DHT |
| Coordinator | One (the bootstrap node) | One per region, with automatic takeover |
| Expert catalogue | Fixed list of 5 types for repeatable tests | Open registration: anyone adds a type with its description and examples |

**Skill profiles (research layer), in short.** For each expert type, record which questions of a small calibration set it gets right, one yes/no bit per question (about 38 bytes for the 300 calibration questions). From these bits any node can compute accuracy per topic, which experts fail together, and team coverage. They are measured **once per expert type, not per peer**, by whoever adds the type, and they do not change when peers join or leave.

## One full story

1. **09:00** You start the coordinator on your Mac (Kathmandu).
2. **09:01** Laptop D (Kathmandu, 3 GB) joins and calls `/join`. There are fewer than 2 combiners and one fits, so D gets **combiner** (`qwen3:4b`). It loads the model and announces.
3. **09:02** PC E (Kathmandu, 2 GB) joins. The combiner does not fit; the first missing type is general, so E hosts `qwen3:1.7b`.
4. **09:03** Mac B (Pokhara, 8 GB) gets the second **combiner**. F, G and H join and fill math, code and medical in Kathmandu.
5. **09:10** A Kathmandu student asks the pen question:
   1. Step 1: math 0.82, general 0.45.
   2. Step 2: math + general.
   3. Step 3: math on G, general on E.
   4. Step 4: both nearby and free.
   5. Step 5: sent to both at once.
   6. Step 6: G answers Rs 162 (4 s); E answers Rs 180 (5 s).
   7. Combining: they disagree, so both go to combiner D, which checks the reasoning and writes the final answer, **Rs 162**, at about 10 s in total.
6. **09:30** G, the only math expert in Kathmandu, shuts down. 30 s later its entries expire. The coordinator sees math missing in Kathmandu, finds H with free memory, and calls `/assign`. H loads math and announces; math questions from Kathmandu work again.
7. **All day** clients post what they ask, and new hosts get copies of the most-asked expert types.

Timings in this story are illustrative.

## All parameters

| Parameter | Default | Used in | Reason |
| --- | --- | --- | --- |
| Deadline | 20 s | Routing, hosts, combining | Room for experts plus synthesis; tune |
| Combiner reserve | about 6 s (estimated) | Combining | Time for the combiner to read and write |
| Experts per question | up to 3 | Step 2 | More adds compute with little gain |
| Selection threshold | ratio 0.8 × best (or gap 0.05); fixed in step 8 | Step 2 | Keeps close matches, drops weak ones |
| Expert time budget | deadline minus combiner reserve (about 14 s) | Step 4, placement | Experts must finish in time for the combiner |
| Fit check | fits memory and answers within the budget | Placement, repair | No expert on a host that routing would always skip |
| Second opinion | add general if fewer than 2 chosen | Step 2 | Always at least two views |
| Agreement threshold | embedding similarity above 0.9 | Combining | Skip the combiner when answers say the same |
| Safety cap on answer length | about 1,024 tokens | Hosts | Stops runaway loops; the deadline is the real limit |
| Workers per expert | 2 on GPU or Apple Silicon, 1 on CPU | Hosts | Keeps speed predictable |
| Penalty box | 30 s | Step 4 | Faster than waiting for DHT expiry |
| Host announcement / expiry | 5 s / 15 s | DHT | Queue changes quickly |
| Node profile / expiry | 10 s / 30 s | DHT | Slow-changing data |
| Plan re-post / expiry | 30 s / 120 s | DHT | Survives a short coordinator outage |
| Client cache refresh | 2 s | Routing | No DHT lookup per question |
| Plan check by hosts | 15 s | Placement | Safety net if a direct `/assign` fails |
| Coordinator node check | 10 s | Leave detection | Notices a departed host within about 30 s |
| Combiners required | 2 | Placement | One combiner is a single point of failure |
| Demand window | last hour | Placement step 3 | Recent enough to adapt, long enough to be stable |
| Self-benchmark | 64 tokens, median of 3 | Startup | Ignores warm-up and noise |

## How it all links

*(Diagram "Guthi · slow loop and fast loop" is in the claude.ai doc; the text around it describes the same thing.)*

**Slow loop.** Nodes join and call `/join`; the coordinator applies the placement rule and assigns an expert; the host loads it and announces it on the DHT. When a host goes silent, or demand shifts, the coordinator repairs or adds copies.

**Fast loop.** The user's own computer matches the question to expert types, reads the DHT to pick the fastest hosts, asks them in parallel, collects the answers, and either returns them directly (one answer, or all agree) or has a combiner write one final answer.

**How they connect.** Placement decides **what routing can choose from**; what clients ask (demand stats) and which hosts disappear decide **the next placement**. The DHT is the shared memory between the two loops, and every answer returns on the connection the client opened.

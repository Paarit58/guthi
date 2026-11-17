# Step 5: Services, HTTP API and CLI (in-memory swarm)

## Goal
The three roles work end to end inside one process, using the in-memory
registry and recorded answers: a question goes in, a final answer comes out.

## Read first
- docs/design/how-it-works.md: "Life of the swarm" (A to C), "Life of a question"
  (all steps), "Combining", "Who knows what"
- docs/design/technical-implementation.md: "HTTP API per role", "Node lifecycle
  and roles"

## Create
- services/node/hardware_profiler.py: RAM via psutil; memory for models (50% of
  RAM on Apple Silicon, 90% of GPU memory on NVIDIA/AMD, 40% of RAM on CPU-only);
  speed = median of 3 runs of 64 tokens with the smallest expert.
- services/node/role_resolver.py: client always; host if share is true and at
  least one variant passes the fit check; coordinator if configured.
- services/coordinator/coordinator_service.py: handle join (GapFillingPolicy;
  return the assignment or null; publish the plan), handle leave (RepairPlanner).
- services/coordinator/demand_tracker.py: sum clients' stats per region and type.
- services/host/request_queue.py: per-expert asyncio queue; 2 workers on GPU or
  Apple Silicon, 1 on CPU; drop a request (410) when it cannot finish within its
  time budget.
- services/host/host_service.py: load an assigned expert (make-before-break on
  /v1/assign); answer generate requests with the expert prompt and a safety cap
  of about 1,024 tokens; 409 if the expert is not loaded.
- services/client/registry_cache.py: copy expert announcements every 2 s.
- services/client/latency_tracker.py: running average delay per host; 30 s
  penalty box after a failure.
- services/client/question_service.py: the full ask flow (match, select, choose
  hosts with the missing-type rule, ask in parallel with time_budget_s, collect
  until all arrive or the expert time is up, decide, call the combiner within the
  reserve, fall back). Deadline default 20 s.
- services/node/node_runtime.py: composition root for a real node.
- api/app_factory.py, api/routes/, api/schemas/: every endpoint in the
  "HTTP API per role" table.
- cli/node_command.py (guthi node ...), cli/ask_command.py (guthi ask ...).

## Out of scope
Hivemind, heartbeats over the DHT, departure detection by silence (step 6).

## Done when
- Integration test: coordinator + 3 hosts + 1 client in one process with
  InMemoryRegistry and ReplayModelServer; hosts receive assignments by the
  placement rule; a too-slow host stays client-only; a math question returns a
  combined answer; a question where experts agree skips the combiner; a host that
  cannot meet the time budget drops the request.
- guthi node and guthi ask work against real Ollama on one machine
  (manual check, documented in the pull request).
- All checks pass.

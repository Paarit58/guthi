# Step 7: Emulation on one machine

## Goal
Run 6 to 8 real nodes as separate processes on one computer, with emulated
network delay, hardware speed and churn, from one command.

## Read first
- docs/design/technical-implementation.md: "Network emulation, hardware speed and
  churn" (including the shared-Ollama limitation), "Emulation launcher and
  simulator" (emulation part), "Configuration and CLI"

## Create
- configs/regions.yaml: regions and round-trip delays (starting assumptions).
- configs/scenarios/emulation_small.yaml: as in the technical doc.
- adapters/transport/emulated_transport.py: wraps HttpTransport; waits half the
  round-trip time plus jitter (10%) each way; optional loss rate.
- emulation/hardware_emulator.py: each virtual node holds its reply until
  reference time x its speed factor has passed (reference = real time now; trace
  compute_s once traces exist). Logs an overrun when the real time already
  exceeds the target.
- emulation/churn_controller.py: online and offline periods from exponential
  distributions; stops processes abruptly; restarts them; seeded.
- emulation/swarm_launcher.py: composition root; checks Ollama and pulls missing
  models; warns if OLLAMA_NUM_PARALLEL is not 1; starts the coordinator, waits
  for health, starts the other nodes with free ports (subprocess with
  sys.executable); runs the workload from catalogue/examples at the scenario rate;
  stops everything; merges logs into data/runs/<run_id>/ with the scenario file,
  the git commit hash and a summary including the overrun share.
- cli/emulate_command.py: guthi emulate configs/scenarios/emulation_small.yaml

## Out of scope
Benchmark scoring and plots (Phase 2).

## Done when
- guthi emulate runs 6 to 8 nodes for 30 minutes on one Mac with churn, answers
  questions throughout, and the logs show at least one departure and repair.
- The run summary reports the overrun share; at the scenario rate it is under 5%.
- A short emulation (2 minutes, ReplayModelServer) runs in CI on all three systems.
- All checks pass.

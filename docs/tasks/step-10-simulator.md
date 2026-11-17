# Step 10: SimPy simulator

## Goal
Simulate hundreds of peers in virtual time, replaying recorded answers, using the
same domain logic as the real system.

## Read first
- docs/design/technical-implementation.md: "Emulation launcher and simulator"
  (simulation part)
- docs/design/how-it-works.md: "Life of the swarm", "Life of a question",
  "Combining" (measuring the combiner honestly)

## Create
- adapters/clock/simulated_clock.py: Clock backed by the SimPy environment.
- simulation/simulated_peer.py: joins, gets an assignment via the same
  GapFillingPolicy and fit check, posts heartbeats into an InMemoryRegistry with
  the same expiry rules, queues requests, answers after recorded compute time x
  speed factor.
- simulation/workload_generator.py: questions arriving per region at a rate,
  drawn from the test sample, with precomputed question vectors.
- simulation/trace_replayer.py: expert answers, correctness and compute time from
  data/traces; combiner results looked up by question and set of answered types.
- simulation/simulation_engine.py: composition root; reuses domain matching,
  selection, host choice, agreement, combine decision, placement and repair
  unchanged; network delay from the region table as SimPy timeouts; churn from
  exponential distributions.
- Combiner outcome: replay the recorded combiner result. Only if none exists,
  count the combined answer as correct when any expert answer was correct, and
  set combiner_outcome_source to assumed for that question (else recorded).
- configs/scenarios/simulation_500_peers.yaml; cli/simulate_command.py.

## Done when
- 500 peers for 1 simulated hour finish in a few minutes on a laptop.
- Results report the share of assumed combiner outcomes and accuracy with and
  without them.
- Same seed gives identical metrics. All checks pass.

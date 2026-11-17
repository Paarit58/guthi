# Step 11: Validation and baselines

## Goal
Show the simulator matches the emulated system, and compare Guthi against
baselines at scale.

## Read first
- docs/design/technical-implementation.md: "Evaluation" (metrics, baselines,
  experiments), "Network emulation, hardware speed and churn" (known limitation)

## Create
- A validation experiment: the emulation_small scenario run in both emulation and
  simulation; compare accuracy and latency distributions; write the comparison to
  data/reports/validation.md. Use only emulation runs with overruns under 5%.
- Baselines B1 to B5 as in the technical doc (B5 as labelled reference values).
- Experiments E3 to E6 at 50, 200 and 500 peers with churn 0, 10, 20 and 40%,
  including the missing-type share.

## Done when
- The validation report shows the simulator within an agreed tolerance of
  emulation (state the tolerance and the overrun share in the report).
- Charts compare Guthi with each baseline. All checks pass.

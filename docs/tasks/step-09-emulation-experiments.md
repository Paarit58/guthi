# Step 9: Experiments in emulation

## Goal
Run repeatable experiments on the emulated swarm and produce the first result
charts.

## Read first
- docs/design/technical-implementation.md: "Evaluation" (metrics, baselines,
  experiments)

## Create
- evaluation/experiment_runner.py: runs a scenario with a list of benchmark test
  questions instead of example questions; repeats with 3 seeds; stores per-question
  results (answer, correct, latency, experts asked and answered, method) in
  data/runs/<run_id>/results.parquet.
- evaluation/metrics.py: accuracy, median and 95th-percentile latency, deadline
  misses, experts per question, combiner skip rate, output tokens per question.
- evaluation/result_plots.py: accuracy vs latency per configuration; latency
  distribution; accuracy vs churn.
- configs/scenarios/ for: single general model (baseline); swarm without churn;
  deadline 10, 20, 30 s; round-trip delay table x1 and x3; churn 0, 10, 20%.

## Done when
- guthi evaluate run <scenario> and guthi evaluate plot <run_id> work.
- Charts exist for: swarm vs single model; deadline vs accuracy; churn vs accuracy.
- All checks pass.

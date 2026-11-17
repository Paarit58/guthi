# Step 8: Benchmarks and trace collection

## Goal
Record every model's answer and timing on every benchmark question once, fix the
selection rule from real scores, and record real combiner results, so later steps
can measure accuracy honestly and replay answers in the simulator.

## Read first
- docs/design/technical-implementation.md: "Benchmarks, traces and skill
  profiles", "Evaluation", "Data models" (TraceRecord)
- docs/design/how-it-works.md: "Combining" (measuring accuracy, measuring the
  combiner honestly), "Life of a question" (step 2)

## Create
- domain/models/trace_record.py: TraceRecord as in the technical doc.
- evaluation/benchmark_loader.py: GSM8K (math), MMLU general subjects (general),
  MedMCQA plus MMLU medical subjects (medical), via Hugging Face datasets. Fixed
  seed; calibration (100 per set) and test (300 per set) samples that never
  overlap; stable question ids. Sizes are settings. Code benchmarks come later.
- evaluation/answer_scorer.py: uses domain/combining/answer_extractor.py.
- evaluation/trace_collector.py, resumable, one request at a time:
  1. Expert traces: every model variant in the catalogue on every question, with
     the expert prompt, temperature 0 and the safety cap; one file per model in
     data/traces/<model>.parquet.
  2. Matching check: score every calibration question against every expert
     vector; store the scores.
  3. Combiner traces: for each question, the types the chosen selection rule
     picks (general added if needed); for every set of 2 or 3 of them whose
     recorded answers disagree, run the combiner (both variants) on those answers
     and store a TraceRecord with expert_type_id combiner and the combined types.
     Use the default expert variants.
- cli/evaluate_command.py: guthi evaluate traces and guthi evaluate report.
- The report (data/reports/traces.md): accuracy per model per set; the score
  distribution and how many types the ratio and gap rules keep, with a
  recommended default; best single general model vs best routed expert vs team
  with the real combiner vs "at least one expert right", and the gap between the
  real combiner and that upper bound.

## Done when
- Traces exist for all models on the calibration and test samples, plus combiner
  traces for disagreeing sets (at least on the test sample).
- The selection rule default is set in configs/node.example.yaml and
  how-it-works.md from the report.
- Scorer has unit tests with tricky answer formats. All checks pass.

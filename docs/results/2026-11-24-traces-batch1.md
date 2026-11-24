# Trace batch 1: the 5-model pool (2026-11-23/24)

`guthi evaluate traces --models ...` on 1,000 questions (4 areas × 100 calibration + 150 test),
about 8.6 hours overnight on an Apple M5 (24 GB). 4,999 of 5,000 answers recorded; the last one
(`qwen2-math:1.5b`, one MedMCQA question, repetition loop aborted by Ollama) is recorded as a
wrong answer from now on (decisions D72).

## Accuracy on the test questions (150 per area)

| Model | Math (GSM8K) | Knowledge (MMLU+ARC) | Medical | Logic (BBH) | **All** | s / answer |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3:4b-instruct | 92.0 | 78.0 | 71.3 | 69.3 | **77.7** | 9.8 |
| qwen2.5:7b | 94.0 | 72.0 | 68.0 | 68.0 | 75.5 | 8.5 |
| medgemma:4b | 70.7 | 63.3 | 58.7 | 59.3 | 63.0 | 3.5 |
| qwen3:1.7b | 74.0 | 61.3 | 49.3 | 35.3 | 55.0 | 1.8 |
| qwen2-math:1.5b | 76.7 | 44.0 | 28.9 | 7.3 | 39.2 | 3.4 |

About ±8 points per area at 150 questions.

## What it shows

- The two general models are the strongest in every area. The specialists are weaker even in
  their own field (math: 76.7 vs 92 to 94; medical: 58.7 vs 71.3), so accuracy routing will
  mostly pick the general models and use specialists only where they are measured to help.
- **Teams can beat the best single model.** "At least one member right" (what a perfect
  combiner could reach) for the best pair:

| | Math | Knowledge | Medical | Logic | All |
| --- | --- | --- | --- | --- | --- |
| Best single: qwen3:4b-instruct | 92.0 | 78.0 | 71.3 | 69.3 | 77.7 |
| Ceiling: qwen3:4b-instruct + qwen2.5:7b | 96.7 | 82.0 | 82.7 | 78.7 | **85.0** |
| Ceiling: medgemma:4b + qwen3:4b-instruct | 95.3 | 84.0 | 78.7 | 78.7 | 84.2 |

  Up to +7 points overall (+11 on medical). Batch 2 measures how much of it the real combiner
  reaches, and how the routed teams compare with the 14B.

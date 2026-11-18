"""Experiment metrics from per-question results (technical doc, Evaluation)."""

import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Any

COMBINING_METHODS = ("agreed", "combined", "fallback")


def compute_metrics(rows: Sequence[dict[str, Any]], deadline_s: float) -> dict[str, Any]:
    """Accuracy, latency, deadline misses, experts per question, combiner skips, tokens.

    Questions skipped because no node in their region was online are counted apart and
    left out of the other metrics (they never reached the swarm).
    """
    reached = [r for r in rows if r.get("status") != "skipped"]
    answered = [r for r in reached if r.get("status") == "answered"]
    latencies_s = sorted(float(r["latency_s"]) for r in answered)
    methods = Counter(str(r.get("method")) for r in answered)
    combining_count = sum(methods[m] for m in COMBINING_METHODS)
    missed = [
        r
        for r in reached
        if r.get("status") != "answered"
        or r.get("method") == "timeout"
        or float(r.get("latency_s", 0.0)) > deadline_s
    ]
    return {
        "questions": len(rows),
        "questions_reached": len(reached),
        "questions_skipped": len(rows) - len(reached),
        "accuracy": _share(sum(bool(r.get("is_correct")) for r in reached), len(reached)),
        "latency_median_s": _percentile(latencies_s, 0.5),
        "latency_p95_s": _percentile(latencies_s, 0.95),
        "latency_p99_s": _percentile(latencies_s, 0.99),
        "deadline_miss_share": _share(len(missed), len(reached)),
        "experts_asked_mean": _mean([len(r.get("experts_asked") or []) for r in answered]),
        "experts_answered_mean": _mean([len(r.get("experts_answered") or []) for r in answered]),
        "combiner_skip_share": _share(methods["agreed"], combining_count),
        "output_tokens_mean": _mean([int(r.get("output_tokens") or 0) for r in answered]),
        "method_shares": {m: _share(c, len(answered)) for m, c in sorted(methods.items())},
    }


def summarise_seeds(per_seed: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean and standard deviation over seeds of every numeric metric."""
    keys = [k for k, v in per_seed[0].items() if isinstance(v, int | float)] if per_seed else []
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        values = [float(m[key]) for m in per_seed if m.get(key) is not None]
        if values:
            summary[key] = {
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
    return summary


def _share(count: int, total: int) -> float | None:
    return count / total if total else None


def _mean(values: list[int]) -> float | None:
    return statistics.fmean(values) if values else None


def _percentile(sorted_values: list[float], fraction: float) -> float | None:
    if not sorted_values:
        return None
    index = min(len(sorted_values) - 1, round(fraction * (len(sorted_values) - 1)))
    return sorted_values[index]

"""Tests for experiment metrics."""

import pytest

from guthi.evaluation.metrics import compute_metrics, summarise_seeds

ROWS = [
    {
        "status": "answered",
        "method": "agreed",
        "is_correct": True,
        "latency_s": 4.0,
        "experts_asked": ["math", "general"],
        "experts_answered": ["math", "general"],
        "output_tokens": 300,
    },
    {
        "status": "answered",
        "method": "combined",
        "is_correct": True,
        "latency_s": 12.0,
        "experts_asked": ["math", "general"],
        "experts_answered": ["math", "general"],
        "output_tokens": 500,
    },
    {
        "status": "answered",
        "method": "timeout",
        "is_correct": False,
        "latency_s": 20.5,
        "experts_asked": ["general"],
        "experts_answered": [],
        "output_tokens": 0,
    },
    {"status": "failed", "is_correct": False},
    {"status": "skipped"},
]


def test_computes_accuracy_latency_misses_and_skips() -> None:
    metrics = compute_metrics(ROWS, deadline_s=20)

    assert metrics["questions_skipped"] == 1
    assert metrics["accuracy"] == pytest.approx(2 / 4)
    assert metrics["latency_median_s"] == 12.0
    assert metrics["deadline_miss_share"] == pytest.approx(2 / 4)
    assert metrics["combiner_skip_share"] == pytest.approx(1 / 2)
    assert metrics["experts_asked_mean"] == pytest.approx(5 / 3)
    assert metrics["output_tokens_mean"] == pytest.approx(800 / 3)


def test_handles_no_answers() -> None:
    metrics = compute_metrics([{"status": "skipped"}], deadline_s=20)

    assert metrics["accuracy"] is None
    assert metrics["latency_median_s"] is None


def test_summarises_mean_and_spread_over_seeds() -> None:
    summary = summarise_seeds([{"accuracy": 0.6}, {"accuracy": 0.8}, {"accuracy": None}])

    assert summary["accuracy"]["mean"] == pytest.approx(0.7)
    assert summary["accuracy"]["std"] > 0

"""Tests for LatencyEstimator."""

import pytest

from guthi.domain.routing.latency_estimator import LatencyEstimator


def test_estimates_story_example_for_free_host() -> None:
    estimate_s = LatencyEstimator().estimate_latency_s(
        network_delay_s=0.01, queue_length=0, avg_answer_tokens=250, tokens_per_s=50
    )

    assert estimate_s == pytest.approx(5.01)


def test_counts_waiting_requests_in_the_queue() -> None:
    estimate_s = LatencyEstimator().estimate_latency_s(
        network_delay_s=0.05, queue_length=2, avg_answer_tokens=250, tokens_per_s=80
    )

    assert estimate_s == pytest.approx(9.425)


def test_is_infinite_when_speed_is_zero() -> None:
    estimate_s = LatencyEstimator().estimate_latency_s(
        network_delay_s=0.0, queue_length=0, avg_answer_tokens=250, tokens_per_s=0
    )

    assert estimate_s == float("inf")

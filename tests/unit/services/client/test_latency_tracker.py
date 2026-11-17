"""Tests for LatencyTracker."""

import pytest

from guthi.domain.models.identifiers import NodeId
from guthi.services.client.latency_tracker import LatencyTracker

from tests.fakes import FakeClock


def test_keeps_a_running_average_of_delays() -> None:
    tracker = LatencyTracker(FakeClock(), penalty_box_s=30)
    tracker.record_delay(NodeId("a"), 0.10)
    tracker.record_delay(NodeId("a"), 0.20)

    assert tracker.get_delays_s()[NodeId("a")] == pytest.approx(0.13)


def test_never_records_a_negative_delay() -> None:
    tracker = LatencyTracker(FakeClock(), penalty_box_s=30)
    tracker.record_delay(NodeId("a"), -0.5)

    assert tracker.get_delays_s()[NodeId("a")] == 0.0


def test_releases_a_host_from_the_penalty_box_after_30_seconds() -> None:
    clock = FakeClock()
    tracker = LatencyTracker(clock, penalty_box_s=30)
    tracker.record_failure(NodeId("a"))

    clock.advance(29.9)
    assert tracker.list_penalised_node_ids() == {"a"}
    clock.advance(0.1)
    assert tracker.list_penalised_node_ids() == set()

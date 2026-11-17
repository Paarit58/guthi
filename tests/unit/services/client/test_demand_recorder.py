"""Tests for DemandRecorder."""

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.services.client.demand_recorder import DemandRecorder

from tests.fakes import FakeClock


async def test_counts_the_last_five_minutes_and_posts_stats() -> None:
    clock = FakeClock()
    registry = InMemoryRegistry(clock)
    recorder = DemandRecorder(NodeId("c"), RegionId("ktm"), registry, clock)
    recorder.record_question([ExpertTypeId("math"), ExpertTypeId("general")])
    clock.advance(200)
    recorder.record_question([ExpertTypeId("math")])
    clock.advance(150)  # the first question is now older than 5 minutes

    await recorder.publish_stats()

    stats = (await registry.get("stats"))["c"]
    assert stats["questions_per_type"] == {"math": 1}
    assert stats["region_id"] == "ktm"

"""Tests for DemandTracker."""

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.services.coordinator.demand_tracker import DemandTracker

from tests.fakes import FakeClock


async def test_sums_demand_per_region_and_type_and_skips_bad_entries() -> None:
    registry = InMemoryRegistry(FakeClock())
    for node_id, region_id, count in [("a", "ktm", 3), ("b", "ktm", 2), ("c", "pkr", 7)]:
        stats = {"node_id": node_id, "region_id": region_id, "questions_per_type": {"math": count}}
        await registry.put("stats", node_id, stats, 90)
    await registry.put("stats", "bad", {"node_id": "bad"}, 90)

    demand = await DemandTracker(registry).compute_demand()

    assert demand == {("ktm", "math"): 5, ("pkr", "math"): 7}

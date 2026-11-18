"""Tests for PlanWatcher, the host's safety net for a missed /v1/assign."""

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.domain.models.placement_plan import Assignment, PlacementPlan
from guthi.services.host.plan_watcher import PlanWatcher

from tests.factories import make_assignment
from tests.fakes import FakeClock


class FakeHost:
    node_id = "h1"

    def __init__(self, assignment: Assignment | None, plan_version: int) -> None:
        self.assignment = assignment
        self.plan_version = plan_version
        self.applied: list[tuple[Assignment, int]] = []

    async def apply_assignment(self, assignment: Assignment, plan_version: int) -> None:
        self.applied.append((assignment, plan_version))


async def post_plan(registry: InMemoryRegistry, version: int, expert_type_id: str) -> None:
    plan = PlacementPlan(version=version, assignments=[make_assignment("h1", expert_type_id)])
    await registry.put("plan", "current", plan.model_dump(mode="json"), 120)


async def test_applies_a_newer_different_assignment() -> None:
    registry = InMemoryRegistry(FakeClock())
    host = FakeHost(make_assignment("h1", "general"), plan_version=3)
    await post_plan(registry, version=5, expert_type_id="math")

    await PlanWatcher(registry, host).check_plan()  # type: ignore[arg-type]

    assert [(a.expert_type_id, v) for a, v in host.applied] == [("math", 5)]


async def test_ignores_an_older_or_unchanged_plan() -> None:
    registry = InMemoryRegistry(FakeClock())
    host = FakeHost(make_assignment("h1", "general"), plan_version=5)
    watcher = PlanWatcher(registry, host)  # type: ignore[arg-type]

    await post_plan(registry, version=4, expert_type_id="math")
    await watcher.check_plan()
    await post_plan(registry, version=6, expert_type_id="general")
    await watcher.check_plan()

    assert host.applied == []


async def test_ignores_a_missing_or_broken_plan() -> None:
    registry = InMemoryRegistry(FakeClock())
    host = FakeHost(None, plan_version=0)
    watcher = PlanWatcher(registry, host)  # type: ignore[arg-type]

    await watcher.check_plan()
    await registry.put("plan", "current", {"version": "x"}, 120)
    await watcher.check_plan()

    assert host.applied == []

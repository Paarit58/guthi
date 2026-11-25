"""Tests for RepairPlanner with is_model_aware: repairs a missing model, not a missing type."""

from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.repair_planner import RepairPlanner

from tests.factories import make_host
from tests.unit.domain.placement.team_profile import build_model_swarm, make_pool_catalogue

FIT = FitChecker(expert_time_budget_s=14.0, combiner_reserve_s=6.0)


def make_planner(is_model_aware: bool) -> RepairPlanner:
    return RepairPlanner(make_pool_catalogue(), FIT, is_model_aware=is_model_aware)


def departed(others: list, gone_model: str = "best:4b"):  # type: ignore[no-untyped-def]
    gone = make_host("gone")
    swarm = build_model_swarm(
        [(gone, "general", gone_model), *others],
        live_node_ids={host.node_id for host, _, _ in others},
    )
    return gone, swarm


def test_replaces_the_departed_model_although_its_type_has_another_copy() -> None:
    gone, swarm = departed([(make_host("b"), "general", "big:7b"), (make_host("idle"), None, None)])

    decision = make_planner(is_model_aware=True).plan_repair(gone, swarm)

    assert [(a.node_id, a.ollama_model) for a in decision.assignments] == [("idle", "best:4b")]


def test_type_based_repair_still_skips_it() -> None:
    gone, swarm = departed([(make_host("b"), "general", "big:7b"), (make_host("idle"), None, None)])

    assert make_planner(is_model_aware=False).plan_repair(gone, swarm).assignments == []


def test_does_nothing_when_another_copy_of_the_model_remains() -> None:
    gone, swarm = departed(
        [(make_host("a2"), "general", "best:4b"), (make_host("idle"), None, None)]
    )

    assert make_planner(is_model_aware=True).plan_repair(gone, swarm).assignments == []


def test_moves_a_host_whose_model_has_another_copy_not_one_whose_type_has() -> None:
    gone, swarm = departed(
        [
            (make_host("b"), "general", "big:7b"),  # the only big:7b: moving it opens a gap
            (make_host("d1"), "medical", "medical:4b"),
            (make_host("d2"), "medical", "medical:4b"),
        ]
    )

    decision = make_planner(is_model_aware=True).plan_repair(gone, swarm)

    assert [a.node_id for a in decision.assignments] == ["d1"]
    assert decision.assignments[0].ollama_model == "best:4b"


def test_needs_a_host_that_runs_that_exact_model() -> None:
    laptop = make_host("laptop", model_memory_gb=3.0, tokens_per_s=30.0)  # best:4b too slow
    gone, swarm = departed([(laptop, None, None)])

    decision = make_planner(is_model_aware=True).plan_repair(gone, swarm)

    assert decision.assignments == []
    assert decision.missing == {"ktm": ["general"]}

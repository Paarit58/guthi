"""Tests for RepairPlanner: what to do when a host leaves."""

import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.identifiers import NodeId
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.repair_planner import RepairPlanner

from tests.factories import make_host
from tests.unit.domain.placement.swarm_builder import build_swarm

DELAYS_MS = {
    ("ktm", "pkr"): 20,
    ("ktm", "del"): 50,
    ("ktm", "fra"): 180,
}


@pytest.fixture
def planner(catalogue: ExpertCatalogue, fit_checker: FitChecker) -> RepairPlanner:
    return RepairPlanner(catalogue, fit_checker)


def departed_swarm(departed_type: str, others: list, **kwargs: object):  # type: ignore[no-untyped-def]
    """A swarm whose plan still lists the departed host 'gone' (ktm) but not as live."""
    gone = make_host("gone")
    swarm = build_swarm([(gone, departed_type), *others], **kwargs)  # type: ignore[arg-type]
    live = [host for host in swarm.live_hosts if host.node_id != "gone"]
    return gone, type(swarm)(
        plan=swarm.plan, live_hosts=live, demand={}, region_delays_ms=swarm.region_delays_ms
    )


def test_does_nothing_when_another_copy_remains_in_region(planner: RepairPlanner) -> None:
    gone, swarm = departed_swarm("math", [(make_host("m2"), "math"), (make_host("idle"), None)])

    decision = planner.plan_repair(gone, swarm)

    assert decision.assignments == []
    assert decision.missing == {}


def test_prefers_an_idle_host_in_the_same_region(planner: RepairPlanner) -> None:
    gone, swarm = departed_swarm(
        "math",
        [
            (make_host("g1"), "general"),
            (make_host("g2"), "general"),
            (make_host("idle"), None),
        ],
    )

    decision = planner.plan_repair(gone, swarm)

    assert [(a.node_id, a.expert_type_id) for a in decision.assignments] == [("idle", "math")]


def test_moves_a_host_whose_type_has_another_copy(planner: RepairPlanner) -> None:
    gone, swarm = departed_swarm(
        "math",
        [
            (make_host("only_code"), "code"),
            (make_host("g1"), "general"),
            (make_host("g2"), "general"),
        ],
    )

    decision = planner.plan_repair(gone, swarm)

    assert [a.node_id for a in decision.assignments] == ["g1"]


def test_uses_nearest_region_when_home_region_has_no_fitting_host(
    planner: RepairPlanner,
) -> None:
    gone, swarm = departed_swarm(
        "medical",
        [
            (make_host("small", model_memory_gb=2.0), None),
            (make_host("far", region_id="fra"), None),
            (make_host("near", region_id="del"), None),
        ],
        region_delays_ms=DELAYS_MS,
    )

    decision = planner.plan_repair(gone, swarm)

    assert [(a.node_id, a.expert_type_id) for a in decision.assignments] == [("near", "medical")]


def test_marks_type_missing_when_no_host_anywhere_fits(planner: RepairPlanner) -> None:
    gone, swarm = departed_swarm("medical", [(make_host("small", model_memory_gb=2.0), None)])

    decision = planner.plan_repair(gone, swarm)

    assert decision.assignments == []
    assert decision.missing == {"ktm": ["medical"]}


def test_applies_repair_to_the_plan(planner: RepairPlanner) -> None:
    gone, swarm = departed_swarm(
        "math", [(make_host("g1"), "general"), (make_host("g2"), "general")]
    )
    decision = planner.plan_repair(gone, swarm)

    plan = planner.apply_repair(swarm.plan, decision)

    assert plan.version == swarm.plan.version + 1
    by_node = {a.node_id: a.expert_type_id for a in plan.assignments}
    assert NodeId("gone") not in by_node
    assert by_node == {"g1": "math", "g2": "general"}

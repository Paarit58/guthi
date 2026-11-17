"""Tests for GapFillingPolicy, the MVP placement rule."""

import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.gap_filling_policy import GapFillingPolicy

from tests.factories import make_host
from tests.unit.domain.placement.swarm_builder import build_swarm

FULL_KTM = [
    (make_host("c1"), "combiner"),
    (make_host("c2", region_id="pkr"), "combiner"),
    (make_host("g"), "general"),
    (make_host("m"), "math"),
    (make_host("k"), "code"),
    (make_host("d"), "medical"),
]


@pytest.fixture
def policy(catalogue: ExpertCatalogue, fit_checker: FitChecker) -> GapFillingPolicy:
    return GapFillingPolicy(catalogue, fit_checker, combiners_required=2)


def test_places_the_combiner_first(policy: GapFillingPolicy) -> None:
    assignment = policy.assign_joining_host(make_host("new"), build_swarm([]))

    assert assignment is not None
    assert assignment.expert_type_id == "combiner"
    assert assignment.ollama_model == "combiner:0"  # 4.7 GB is too slow for the reserve


def test_places_a_second_combiner_before_any_expert(policy: GapFillingPolicy) -> None:
    swarm = build_swarm([(make_host("c1"), "combiner")])

    assignment = policy.assign_joining_host(make_host("new", region_id="pkr"), swarm)

    assert assignment is not None
    assert assignment.expert_type_id == "combiner"


def test_fills_first_missing_type_in_catalogue_order(policy: GapFillingPolicy) -> None:
    swarm = build_swarm([(make_host("c1"), "combiner"), (make_host("c2"), "combiner")])

    assignment = policy.assign_joining_host(make_host("new"), swarm)

    assert assignment is not None
    assert (assignment.expert_type_id, assignment.ollama_model) == ("general", "general:1")


def test_fills_gaps_before_adding_copies(policy: GapFillingPolicy) -> None:
    swarm = build_swarm(
        [
            (make_host("c1"), "combiner"),
            (make_host("c2"), "combiner"),
            (make_host("g"), "general"),
            (make_host("m"), "math"),
        ],
        demand={("ktm", "math"): 500},
    )

    assignment = policy.assign_joining_host(make_host("new"), swarm)

    assert assignment is not None
    assert assignment.expert_type_id == "code"


def test_counts_gaps_per_region(policy: GapFillingPolicy) -> None:
    swarm = build_swarm(FULL_KTM)

    assignment = policy.assign_joining_host(make_host("new", region_id="pkr"), swarm)

    assert assignment is not None
    assert assignment.expert_type_id == "general"


def test_adds_copy_of_highest_demand_per_copy(policy: GapFillingPolicy) -> None:
    swarm = build_swarm(
        [*FULL_KTM, (make_host("g2"), "general")],
        demand={("ktm", "general"): 90, ("ktm", "math"): 50, ("ktm", "code"): 10},
    )

    assignment = policy.assign_joining_host(make_host("new"), swarm)

    # general: 90 / (2 + 1) = 30; math: 50 / (1 + 1) = 25
    assert assignment is not None
    assert assignment.expert_type_id == "general"


def test_skips_a_gap_the_host_cannot_run(policy: GapFillingPolicy) -> None:
    small = make_host("new", region_id="pkr", model_memory_gb=2.0)
    swarm = build_swarm(
        [
            *FULL_KTM,
            (make_host("pg", region_id="pkr", model_memory_gb=2.0), "general"),
            (make_host("pm", region_id="pkr", model_memory_gb=2.0), "math"),
            (make_host("pk", region_id="pkr", model_memory_gb=2.0), "code"),
        ],
        demand={("pkr", "math"): 10},
    )

    assignment = policy.assign_joining_host(small, swarm)

    assert assignment is not None
    assert assignment.expert_type_id == "math"


def test_gives_slow_cpu_host_no_assignment(policy: GapFillingPolicy) -> None:
    cpu_laptop = make_host("cpu", model_memory_gb=3.0, tokens_per_s=10)

    assert policy.assign_joining_host(cpu_laptop, build_swarm([])) is None


def test_ignores_assignments_of_departed_hosts(policy: GapFillingPolicy) -> None:
    swarm = build_swarm([(make_host("c1"), "combiner"), (make_host("c2"), "combiner")])
    swarm_without_c2 = type(swarm)(
        plan=swarm.plan,
        live_hosts=swarm.live_hosts[:1],
        demand={},
        region_delays_ms={},
    )

    assignment = policy.assign_joining_host(make_host("new"), swarm_without_c2)

    assert assignment is not None
    assert assignment.expert_type_id == "combiner"


def test_never_rebalances(policy: GapFillingPolicy) -> None:
    assert policy.rebalance(build_swarm(FULL_KTM)) == []

"""Tests for TeamCoveragePolicy: place the models the accuracy router needs (Phase E)."""

import pytest

from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.model_need import compute_model_need
from guthi.domain.placement.team_coverage_policy import TeamCoveragePolicy

from tests.factories import make_host
from tests.unit.domain.placement.team_profile import (
    POOL_PROFILE,
    build_model_swarm,
    make_pool_catalogue,
)

COMBINERS = [
    (make_host("c1"), "combiner", "best:4b"),
    (make_host("c2", region_id="pkr"), "combiner", "best:4b"),
]
COVERED_KTM = [
    *COMBINERS,
    (make_host("a"), "general", "best:4b"),
    (make_host("b"), "general", "big:7b"),
    (make_host("d"), "medical", "medical:4b"),
]


def make_policy(combiner_calls_per_question: float = 0.26) -> TeamCoveragePolicy:
    return TeamCoveragePolicy(
        make_pool_catalogue(),
        FitChecker(expert_time_budget_s=14.0, combiner_reserve_s=6.0),
        compute_model_need(POOL_PROFILE, team_size=2),
        combiners_required=2,
        combiner_calls_per_question=combiner_calls_per_question,
    )


def place(swarm_hosts: list, host=None, **kwargs: float) -> tuple[str, str]:  # type: ignore[no-untyped-def]
    assignment = make_policy(**kwargs).assign_joining_host(
        host or make_host("new"), build_model_swarm(swarm_hosts)
    )
    assert assignment is not None
    return assignment.expert_type_id, assignment.ollama_model


def test_places_the_most_accurate_combiner_that_fits_not_the_largest() -> None:
    assert place([]) == ("combiner", "best:4b")


def test_a_host_too_slow_for_any_combiner_gets_an_expert_instead() -> None:
    # 60 tokens/s on 1 GB: best:4b as combiner needs 10.4 s (> 6 s), as expert 10.4 s (< 14 s).
    slow = make_host("new", tokens_per_s=60.0)

    assert place([], slow) == ("general", "best:4b")


def test_places_the_most_needed_model_first_after_the_combiners() -> None:
    assert place(COMBINERS) == ("general", "best:4b")


def test_covers_the_next_most_needed_model_missing_in_the_region() -> None:
    swarm = [*COMBINERS, (make_host("a"), "general", "best:4b")]

    assert place(swarm) == ("general", "big:7b")


def test_counts_models_not_types_so_a_general_copy_does_not_hide_a_missing_model() -> None:
    swarm = [*COMBINERS, (make_host("b"), "general", "big:7b")]

    assert place(swarm) == ("general", "best:4b")


def test_covers_each_region_separately() -> None:
    assert place(COVERED_KTM, make_host("new", region_id="pkr")) == ("general", "best:4b")


def test_adds_copies_where_need_per_copy_is_highest() -> None:
    # need per copy: best 1.0/2, big 0.6/2, medical 0.4/2, combiner 0.26/2.
    assert place(COVERED_KTM) == ("general", "best:4b")

    with_best_copies = [
        *COVERED_KTM,
        (make_host("a2"), "general", "best:4b"),
        (make_host("a3"), "general", "best:4b"),
    ]  # best now 1.0/4 = 0.25 < big 0.3
    assert place(with_best_copies) == ("general", "big:7b")


def test_combiners_get_copies_by_their_share_of_calls() -> None:
    assert place(COVERED_KTM, combiner_calls_per_question=3.0) == ("combiner", "best:4b")


def test_a_slow_host_gets_the_most_accurate_backup_that_fits() -> None:
    # 30 tokens/s on 1 GB: best:4b needs 20.8 s (> 14 s), small:1.7b 11.7 s.
    laptop = make_host("new", model_memory_gb=3.0, tokens_per_s=30.0)

    assert place(COVERED_KTM, laptop) == ("general", "small:1.7b")


def test_backups_spread_over_the_region() -> None:
    laptop = make_host("new", model_memory_gb=3.0, tokens_per_s=30.0)
    swarm = [*COVERED_KTM, (make_host("s"), "general", "small:1.7b")]

    assert place(swarm, laptop) == ("math", "math:1.5b")


def test_returns_none_when_nothing_fits() -> None:
    tiny = make_host("new", model_memory_gb=0.5)

    assert make_policy().assign_joining_host(tiny, build_model_swarm(COVERED_KTM)) is None


def test_ignores_hosts_that_are_not_live() -> None:
    swarm = build_model_swarm(
        [*COMBINERS, (make_host("a"), "general", "best:4b")], live_node_ids={"c1", "c2"}
    )

    assignment = make_policy().assign_joining_host(make_host("new"), swarm)

    assert assignment is not None
    assert assignment.ollama_model == "best:4b"


def test_never_reshuffles() -> None:
    assert make_policy().rebalance(build_model_swarm(COVERED_KTM)) == []


def test_skips_profile_models_missing_from_the_catalogue() -> None:
    from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue

    catalogue = ExpertCatalogue(
        [t for t in make_pool_catalogue().list_expert_types() if t.expert_type_id != "medical"]
    )
    policy = TeamCoveragePolicy(
        catalogue,
        FitChecker(expert_time_budget_s=14.0, combiner_reserve_s=6.0),
        compute_model_need(POOL_PROFILE, team_size=2),
    )
    swarm = build_model_swarm(COVERED_KTM[:-1])  # no medical host

    assignment = policy.assign_joining_host(make_host("new"), swarm)

    assert assignment is not None
    assert assignment.ollama_model == "best:4b"  # a copy, not the unknown medical model


@pytest.mark.parametrize("calls", [-0.1])
def test_rejects_a_negative_combiner_share(calls: float) -> None:
    with pytest.raises(ValueError):
        make_policy(combiner_calls_per_question=calls)

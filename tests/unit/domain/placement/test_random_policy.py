"""Tests for RandomPolicy, the random placement baseline."""

import numpy as np

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.random_policy import RandomPolicy

from tests.factories import make_host
from tests.unit.domain.placement.swarm_builder import build_swarm


def assign_with_seed(catalogue: ExpertCatalogue, fit_checker: FitChecker, seed: int) -> list[str]:
    policy = RandomPolicy(catalogue, fit_checker, np.random.default_rng(seed))
    chosen = []
    for index in range(20):
        assignment = policy.assign_joining_host(make_host(f"n{index}"), build_swarm([]))
        assert assignment is not None
        chosen.append(assignment.expert_type_id)
    return chosen


def test_gives_same_choices_for_same_seed(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    assert assign_with_seed(catalogue, fit_checker, 7) == assign_with_seed(
        catalogue, fit_checker, 7
    )


def test_chooses_several_types_over_many_joins(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    assert len(set(assign_with_seed(catalogue, fit_checker, 1))) >= 3


def test_only_chooses_types_that_fit(catalogue: ExpertCatalogue, fit_checker: FitChecker) -> None:
    policy = RandomPolicy(catalogue, fit_checker, np.random.default_rng(0))
    small = make_host("s", model_memory_gb=1.05)

    for _ in range(10):
        assignment = policy.assign_joining_host(small, build_swarm([]))
        assert assignment is not None
        assert assignment.expert_type_id == "math"


def test_gives_slow_host_no_assignment(catalogue: ExpertCatalogue, fit_checker: FitChecker) -> None:
    policy = RandomPolicy(catalogue, fit_checker, np.random.default_rng(0))

    assert policy.assign_joining_host(make_host("cpu", tokens_per_s=5), build_swarm([])) is None
    assert policy.rebalance(build_swarm([])) == []

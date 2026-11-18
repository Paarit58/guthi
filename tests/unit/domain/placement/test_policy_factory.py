"""Tests for the placement policy factory and the coverage policy stub."""

import numpy as np
import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.placement.coverage_policy import CoveragePolicy
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.gap_filling_policy import GapFillingPolicy
from guthi.domain.placement.policy_factory import create_placement_policy
from guthi.domain.placement.random_policy import RandomPolicy

from tests.factories import make_host
from tests.unit.domain.placement.swarm_builder import build_swarm


@pytest.mark.parametrize(
    ("name", "kind"),
    [("gap_filling", GapFillingPolicy), ("random", RandomPolicy), ("coverage", CoveragePolicy)],
)
def test_creates_each_policy_by_name(
    name: str, kind: type, catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    policy = create_placement_policy(name, catalogue, fit_checker, np.random.default_rng(0), 2)

    assert isinstance(policy, kind)
    assert policy.name == name


def test_rejects_an_unknown_policy(catalogue: ExpertCatalogue, fit_checker: FitChecker) -> None:
    with pytest.raises(ValueError):
        create_placement_policy("fastest", catalogue, fit_checker, np.random.default_rng(0), 2)


def test_coverage_policy_is_a_stub(catalogue: ExpertCatalogue, fit_checker: FitChecker) -> None:
    policy = CoveragePolicy(catalogue, fit_checker)

    with pytest.raises(NotImplementedError):
        policy.assign_joining_host(make_host("a"), build_swarm([]))
    with pytest.raises(NotImplementedError):
        policy.rebalance(build_swarm([]))

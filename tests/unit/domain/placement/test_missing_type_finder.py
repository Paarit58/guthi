"""Tests for MissingTypeFinder: types no host in a region can run."""

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.missing_type_finder import MissingTypeFinder

from tests.factories import make_host
from tests.unit.domain.placement.swarm_builder import build_swarm


def test_marks_medical_missing_in_a_region_of_small_hosts(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    swarm = build_swarm(
        [
            (make_host("big"), "medical"),
            (make_host("p1", region_id="pkr", model_memory_gb=2.0), "general"),
            (make_host("p2", region_id="pkr", model_memory_gb=2.0), None),
        ]
    )

    missing = MissingTypeFinder(catalogue, fit_checker).find_missing_types(swarm)

    assert missing == {"pkr": ["medical"]}


def test_reports_nothing_when_every_region_can_run_every_type(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    swarm = build_swarm([(make_host("a"), None), (make_host("b", region_id="pkr"), None)])

    assert MissingTypeFinder(catalogue, fit_checker).find_missing_types(swarm) == {}

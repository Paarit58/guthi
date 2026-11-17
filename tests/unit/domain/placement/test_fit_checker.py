"""Tests for FitChecker: memory and speed."""

import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.identifiers import ExpertTypeId
from guthi.domain.placement.fit_checker import FitChecker

from tests.factories import make_host


def test_estimates_answer_time_scaled_by_model_size(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    medical = catalogue.get_expert_type(ExpertTypeId("medical"))
    host = make_host("a", tokens_per_s=100, benchmark_model_memory_gb=1.0)

    answer_time_s = fit_checker.estimate_answer_time_s(host, medical, medical.variants[0])

    assert answer_time_s == pytest.approx(300 / (100 * 1.0 / 3.3))


def test_rejects_variant_larger_than_model_memory(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    medical = catalogue.get_expert_type(ExpertTypeId("medical"))

    assert not fit_checker.can_run(
        make_host("a", model_memory_gb=3.0), medical, medical.variants[0]
    )


def test_rejects_expert_that_cannot_answer_within_expert_budget(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    math = catalogue.get_expert_type(ExpertTypeId("math"))

    assert not fit_checker.can_run(make_host("a", tokens_per_s=15), math, math.variants[0])
    assert fit_checker.can_run(make_host("b", tokens_per_s=20), math, math.variants[0])


def test_uses_combiner_reserve_as_budget_for_combiners(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    combiner = catalogue.get_expert_type(ExpertTypeId("combiner"))
    host = make_host("a", tokens_per_s=200)  # 2.5 GB: 3.75 s; 4.7 GB: 7.05 s

    assert fit_checker.can_run(host, combiner, combiner.variants[0])
    assert not fit_checker.can_run(host, combiner, combiner.variants[1])


def test_finds_largest_fitting_variant(catalogue: ExpertCatalogue, fit_checker: FitChecker) -> None:
    general = catalogue.get_expert_type(ExpertTypeId("general"))

    assert fit_checker.find_largest_fitting_variant(make_host("a"), general) == general.variants[1]
    small = make_host("b", model_memory_gb=2.0)
    assert fit_checker.find_largest_fitting_variant(small, general) == general.variants[0]


def test_nothing_fits_a_host_without_benchmark(
    catalogue: ExpertCatalogue, fit_checker: FitChecker
) -> None:
    math = catalogue.get_expert_type(ExpertTypeId("math"))
    host = make_host("a", tokens_per_s=0, benchmark_model_memory_gb=0)

    assert fit_checker.find_largest_fitting_variant(host, math) is None

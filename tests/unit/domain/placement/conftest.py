"""Shared fixtures for placement tests: the MVP catalogue and a fit checker (14 s / 6 s)."""

import pytest

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.placement.fit_checker import FitChecker

from tests.factories import make_mvp_catalogue_types


@pytest.fixture
def catalogue() -> ExpertCatalogue:
    return ExpertCatalogue(make_mvp_catalogue_types())


@pytest.fixture
def fit_checker() -> FitChecker:
    return FitChecker(expert_time_budget_s=14.0, combiner_reserve_s=6.0)

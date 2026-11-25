"""Tests for compute_model_need: how much the accuracy router needs each model."""

import pytest

from guthi.domain.placement.model_need import compute_model_need

from tests.unit.domain.placement.team_profile import POOL_PROFILE


def test_need_is_the_question_share_of_the_clusters_whose_team_has_the_model() -> None:
    need = compute_model_need(POOL_PROFILE, team_size=2)

    assert need.share_by_model == pytest.approx({"best:4b": 1.0, "big:7b": 0.6, "medical:4b": 0.4})


def test_needed_models_are_ordered_most_needed_first() -> None:
    need = compute_model_need(POOL_PROFILE, team_size=2)

    assert need.list_needed_models() == ["best:4b", "big:7b", "medical:4b"]


def test_models_in_no_team_are_backups_most_accurate_first() -> None:
    need = compute_model_need(POOL_PROFILE, team_size=2)

    assert need.backup_models == ["small:1.7b", "math:1.5b"]


def test_a_team_of_one_needs_only_each_cluster_leader() -> None:
    need = compute_model_need(POOL_PROFILE, team_size=1)

    assert need.share_by_model == pytest.approx({"best:4b": 0.6, "medical:4b": 0.4})
    assert need.backup_models == ["big:7b", "small:1.7b", "math:1.5b"]


def test_overall_accuracy_is_kept_for_ranking_combiners() -> None:
    need = compute_model_need(POOL_PROFILE, team_size=2)

    assert need.find_accuracy("best:4b") == pytest.approx(0.8)
    assert need.find_accuracy("not-in-profile") is None

"""Tests for AccuracyRouter: nearest cluster, models ranked by measured accuracy."""

import pytest

from guthi.domain.models.routing_profile import ClusterProfile, RoutingProfile
from guthi.domain.routing.accuracy_router import AccuracyRouter

PROFILE = RoutingProfile(
    embedder_model="test",
    models=["general:4b", "math:1.5b", "medical:4b"],
    overall_accuracy_by_model={"general:4b": 0.8, "math:1.5b": 0.6, "medical:4b": 0.55},
    clusters=[
        ClusterProfile(
            centroid=[1.0, 0.0],
            question_count=20,
            accuracy_by_model={"general:4b": 0.85, "math:1.5b": 0.9, "medical:4b": 0.3},
        ),
        ClusterProfile(
            centroid=[0.0, 1.0],
            question_count=20,
            accuracy_by_model={"general:4b": 0.8, "math:1.5b": 0.2, "medical:4b": 0.95},
        ),
    ],
    unfamiliar_below_similarity=0.5,
)


def test_ranks_models_by_accuracy_in_the_nearest_cluster() -> None:
    router = AccuracyRouter(PROFILE)

    ranked = router.rank_models([0.9, 0.1])

    assert [r.ollama_model for r in ranked] == ["math:1.5b", "general:4b", "medical:4b"]
    assert ranked[0].accuracy == pytest.approx(0.9)
    assert router.find_cluster([0.1, 0.95]) == (1, pytest.approx(0.995, abs=1e-3))


def test_uses_overall_accuracy_for_an_unfamiliar_question() -> None:
    router = AccuracyRouter(PROFILE)

    ranked = router.rank_models([-1.0, -1.0])  # far from every centre

    assert [r.ollama_model for r in ranked] == ["general:4b", "math:1.5b", "medical:4b"]
    assert router.find_cluster([-1.0, -1.0])[0] is None


def test_ranks_only_available_models() -> None:
    ranked = AccuracyRouter(PROFILE).rank_models(
        [0.0, 1.0], available_models={"general:4b", "math:1.5b"}
    )

    assert [r.ollama_model for r in ranked] == ["general:4b", "math:1.5b"]


def test_profile_round_trips_and_rejects_ragged_centroids() -> None:
    assert RoutingProfile.model_validate_json(PROFILE.model_dump_json()) == PROFILE
    with pytest.raises(ValueError):
        PROFILE.model_copy(
            update={
                "clusters": [
                    *PROFILE.clusters,
                    ClusterProfile(centroid=[1.0], question_count=1, accuracy_by_model={}),
                ]
            }
        ).check_consistency()


def test_ranks_models_for_a_stored_cluster_number() -> None:
    router = AccuracyRouter(PROFILE)

    assert [r.ollama_model for r in router.rank_models_for_cluster(1)][0] == "medical:4b"
    assert [r.ollama_model for r in router.rank_models_for_cluster(None)][0] == "general:4b"

"""Tests for building the routing profile from calibration traces."""

import numpy as np
import pytest

from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.domain.models.trace_record import TraceRecord
from guthi.evaluation.routing_profile_builder import (
    build_routing_profile,
    cluster_vectors,
    smooth_accuracy,
)


def test_clusters_separated_groups_and_is_repeatable() -> None:
    generator = np.random.default_rng(0)
    a = generator.normal([5.0, 0.0], 0.1, size=(20, 2))
    b = generator.normal([0.0, 5.0], 0.1, size=(20, 2))
    vectors = np.vstack([a, b])

    labels, centroids = cluster_vectors(vectors, cluster_count=2, seed=1)

    assert len(set(labels[:20])) == 1 and len(set(labels[20:])) == 1
    assert labels[0] != labels[20]
    assert centroids.shape == (2, 2)
    again, _ = cluster_vectors(vectors, cluster_count=2, seed=1)
    assert list(labels) == list(again)


def test_never_makes_more_clusters_than_questions() -> None:
    labels, centroids = cluster_vectors(np.eye(3), cluster_count=10, seed=0)

    assert centroids.shape[0] == 3
    assert sorted(set(labels)) == [0, 1, 2]


def test_smoothing_pulls_small_clusters_toward_overall_accuracy() -> None:
    assert smooth_accuracy(correct=2, total=2, overall=0.5, smoothing_questions=2) == pytest.approx(
        0.75
    )
    assert smooth_accuracy(
        correct=90, total=100, overall=0.5, smoothing_questions=2
    ) == pytest.approx(0.892, abs=1e-3)
    assert smooth_accuracy(correct=0, total=0, overall=0.6, smoothing_questions=5) == pytest.approx(
        0.6
    )


def record(model: str, question_id: str, is_correct: bool) -> TraceRecord:
    return TraceRecord(
        question_id=QuestionId(question_id),
        benchmark="b",
        expert_type_id=ExpertTypeId("general"),
        ollama_model=model,
        text="Answer: x",
        is_correct=is_correct,
        prompt_tokens=1,
        output_tokens=1,
        compute_s=1.0,
    )


def test_builds_per_cluster_accuracy_from_traces() -> None:
    question_ids = [f"m{i}" for i in range(10)] + [f"d{i}" for i in range(10)]
    vectors = np.vstack([np.tile([1.0, 0.0], (10, 1)), np.tile([0.0, 1.0], (10, 1))])
    records = {
        "math-model": {q: record("math-model", q, q.startswith("m")) for q in question_ids},
        "med-model": {q: record("med-model", q, q.startswith("d")) for q in question_ids},
    }

    profile, assignments = build_routing_profile(
        question_ids,
        vectors,
        records,
        embedder_model="test",
        cluster_count=2,
        seed=0,
        smoothing_questions=0,
        unfamiliar_below_similarity=0.2,
    )

    by_question = dict(zip(question_ids, assignments, strict=True))
    math_cluster = profile.clusters[by_question["m0"]]
    assert math_cluster.accuracy_by_model == {"math-model": 1.0, "med-model": 0.0}
    assert profile.overall_accuracy_by_model == {"math-model": 0.5, "med-model": 0.5}
    assert math_cluster.question_count == 10

"""Build the routing profile: cluster the calibration questions by meaning, then measure every
model's accuracy in each cluster from the traces (Avengers-style routing, decisions D69)."""

from collections.abc import Mapping, Sequence

import numpy as np

from guthi.config.evaluation_settings import EvaluationSettings
from guthi.domain.models.routing_profile import ClusterProfile, RoutingProfile
from guthi.domain.models.trace_record import TraceRecord
from guthi.domain.routing.accuracy_router import AccuracyRouter
from guthi.evaluation.trace_store import TraceStore
from guthi.ports.embedder import Embedder

KMEANS_ITERATIONS = 50


def cluster_vectors(
    vectors: np.ndarray, cluster_count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means (cosine similarity) with k-means++ starting centres.

    Returns each vector's cluster and the (normalised) centres. Never makes more clusters
    than there are vectors. Seeded, so the same input always gives the same clusters.
    """
    normalised = _normalise(np.asarray(vectors, dtype=float))
    count = min(cluster_count, len(normalised))
    generator = np.random.default_rng(seed)
    centres = [normalised[int(generator.integers(len(normalised)))]]
    while len(centres) < count:  # k-means++: far points are more likely to start a cluster
        distance = 1.0 - np.max(normalised @ np.asarray(centres).T, axis=1)
        distance = np.clip(distance, 0.0, None)
        if distance.sum() == 0:
            remaining = [
                i
                for i in range(len(normalised))
                if not any(np.allclose(normalised[i], c) for c in centres)
            ]
            centres.append(normalised[remaining[0]] if remaining else normalised[0])
            continue
        centres.append(
            normalised[int(generator.choice(len(normalised), p=distance / distance.sum()))]
        )
    centroids = np.asarray(centres)
    labels = np.argmax(normalised @ centroids.T, axis=1)
    for _ in range(KMEANS_ITERATIONS):
        updated = centroids.copy()
        for index in range(count):
            members = normalised[labels == index]
            if len(members):
                updated[index] = members.mean(axis=0)
        updated = _normalise(updated)
        new_labels = np.argmax(normalised @ updated.T, axis=1)
        centroids = updated
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return labels, centroids


def smooth_accuracy(correct: int, total: int, overall: float, smoothing_questions: float) -> float:
    """Accuracy in a cluster, pulled toward the model's overall accuracy as if
    `smoothing_questions` extra questions were answered at that overall rate, so a
    cluster with few questions is not trusted too much."""
    return (correct + smoothing_questions * overall) / (total + smoothing_questions or 1.0)


def build_routing_profile(
    question_ids: Sequence[str],
    vectors: np.ndarray,
    records_by_model: Mapping[str, Mapping[str, TraceRecord]],
    embedder_model: str,
    cluster_count: int,
    seed: int,
    smoothing_questions: float,
    unfamiliar_below_similarity: float,
) -> tuple[RoutingProfile, list[int]]:
    """The profile from calibration questions (ids and vectors in the same order), and each
    question's cluster. A question a model never answered counts as wrong for it."""
    labels, centroids = cluster_vectors(vectors, cluster_count, seed)
    models = sorted(records_by_model)
    overall = {
        model: sum(
            bool(records_by_model[model].get(q) and records_by_model[model][q].is_correct)
            for q in question_ids
        )
        / max(len(question_ids), 1)
        for model in models
    }
    clusters = []
    for index in range(len(centroids)):
        members = [q for q, label in zip(question_ids, labels, strict=True) if label == index]
        accuracy = {}
        for model in models:
            correct = sum(
                bool(records_by_model[model].get(q) and records_by_model[model][q].is_correct)
                for q in members
            )
            accuracy[model] = round(
                smooth_accuracy(correct, len(members), overall[model], smoothing_questions), 4
            )
        clusters.append(
            ClusterProfile(
                centroid=[round(float(v), 6) for v in centroids[index]],
                question_count=len(members),
                accuracy_by_model=accuracy,
            )
        )
    profile = RoutingProfile(
        embedder_model=embedder_model,
        models=models,
        overall_accuracy_by_model={m: round(v, 4) for m, v in overall.items()},
        clusters=clusters,
        unfamiliar_below_similarity=unfamiliar_below_similarity,
    )
    return profile, [int(label) for label in labels]


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


async def create_routing_profile(
    store: TraceStore,
    embedder: Embedder,
    embedder_model: str,
    models: Sequence[str],
    settings: EvaluationSettings,
) -> RoutingProfile:
    """Embed every question, build the profile from the calibration questions and the given
    models' traces, give every question its nearest cluster, and save both in the store."""
    questions = store.load_questions()
    vectors = np.asarray(await embedder.embed([q.text for q in questions]), dtype=float)
    calibration = [i for i, q in enumerate(questions) if q.split == "calibration"]
    records: dict[str, dict[str, TraceRecord]] = {
        m: {str(r.question_id): r for r in store.load_expert_records(m)} for m in models
    }
    profile, _ = build_routing_profile(
        [questions[i].question_id for i in calibration],
        vectors[calibration],
        records,
        embedder_model=embedder_model,
        cluster_count=settings.routing_cluster_count,
        seed=settings.seed,
        smoothing_questions=settings.routing_smoothing_questions,
        unfamiliar_below_similarity=settings.routing_unfamiliar_below_similarity,
    )
    router = AccuracyRouter(profile)
    clusters: dict[str, int | None] = {
        str(q.question_id): router.find_cluster(list(v))[0]
        for q, v in zip(questions, vectors, strict=True)
    }
    store.save_routing_profile(profile)
    store.save_question_clusters(clusters)
    return profile


def form_teams(
    profile: RoutingProfile, clusters: Mapping[str, int | None], team_size: int
) -> dict[str, list[str]]:
    """Each question's team: the team_size best models for its cluster, best first."""
    router = AccuracyRouter(profile)
    return {
        question_id: [r.ollama_model for r in router.rank_models_for_cluster(cluster)[:team_size]]
        for question_id, cluster in clusters.items()
    }

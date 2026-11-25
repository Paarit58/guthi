"""A small model pool, its catalogue and routing profile for team-coverage placement tests."""

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_type import ExpertRole, ExpertType, ExpertVariant
from guthi.domain.models.identifiers import ExpertTypeId, NodeId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment, PlacementPlan
from guthi.domain.models.routing_profile import ClusterProfile, RoutingProfile
from guthi.domain.placement.placement_policy import SwarmState


def _make_type(
    expert_type_id: str, variants: list[tuple[str, float]], role: ExpertRole = ExpertRole.EXPERT
) -> ExpertType:
    return ExpertType(
        expert_type_id=ExpertTypeId(expert_type_id),
        description=f"{expert_type_id} questions",
        role=role,
        variants=[ExpertVariant(ollama_model=m, memory_gb=gb) for m, gb in variants],
        examples_file=f"examples/{expert_type_id}.txt" if role is ExpertRole.EXPERT else None,
        avg_answer_tokens=250,
    )


def make_pool_catalogue() -> ExpertCatalogue:
    """Like catalogue/experts_pool.yaml: 3 general sizes, math, medical; 2 combiner models."""
    return ExpertCatalogue(
        [
            _make_type("general", [("small:1.7b", 1.4), ("best:4b", 2.5), ("big:7b", 4.7)]),
            _make_type("math", [("math:1.5b", 1.0)]),
            _make_type("medical", [("medical:4b", 3.3)]),
            _make_type("combiner", [("best:4b", 2.5), ("big:7b", 4.7)], role=ExpertRole.COMBINER),
        ]
    )


# Cluster 0 (60 questions): team best:4b + big:7b. Cluster 1 (40): medical:4b + best:4b.
# Need: best:4b 1.0, big:7b 0.6, medical:4b 0.4; backups: small:1.7b (0.57), math:1.5b (0.42).
POOL_PROFILE = RoutingProfile(
    embedder_model="test",
    models=["small:1.7b", "best:4b", "big:7b", "math:1.5b", "medical:4b"],
    overall_accuracy_by_model={
        "small:1.7b": 0.57,
        "best:4b": 0.8,
        "big:7b": 0.72,
        "math:1.5b": 0.42,
        "medical:4b": 0.63,
    },
    clusters=[
        ClusterProfile(
            centroid=[1.0, 0.0],
            question_count=60,
            accuracy_by_model={
                "small:1.7b": 0.6,
                "best:4b": 0.85,
                "big:7b": 0.8,
                "math:1.5b": 0.5,
                "medical:4b": 0.55,
            },
        ),
        ClusterProfile(
            centroid=[0.0, 1.0],
            question_count=40,
            accuracy_by_model={
                "small:1.7b": 0.5,
                "best:4b": 0.8,
                "big:7b": 0.6,
                "math:1.5b": 0.3,
                "medical:4b": 0.9,
            },
        ),
    ],
    unfamiliar_below_similarity=0.2,
)


def build_model_swarm(
    hosts_with_models: list[tuple[NodeProfile, str | None, str | None]],
    live_node_ids: set[str] | None = None,
) -> SwarmState:
    """A swarm whose hosts each run (type, model) or nothing; all live unless listed."""
    assignments = [
        Assignment(node_id=host.node_id, expert_type_id=ExpertTypeId(t), ollama_model=m)
        for host, t, m in hosts_with_models
        if t is not None and m is not None
    ]
    live = [
        host
        for host, _, _ in hosts_with_models
        if live_node_ids is None or host.node_id in {NodeId(n) for n in live_node_ids}
    ]
    return SwarmState(
        plan=PlacementPlan(version=1, assignments=assignments),
        live_hosts=live,
        demand={},
        region_delays_ms={},
    )

"""Small builders of domain objects for tests."""

from guthi.domain.models.answer import ExpertAnswer
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.expert_type import ExpertRole, ExpertType, ExpertVariant
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, QuestionId, RegionId
from guthi.domain.models.node_profile import HardwareProfile, NodeProfile, Role
from guthi.domain.models.placement_plan import Assignment


def make_expert_type(
    expert_type_id: str,
    memory_gb_per_variant: list[float],
    role: ExpertRole = ExpertRole.EXPERT,
) -> ExpertType:
    """Build a small ExpertType for tests."""
    return ExpertType(
        expert_type_id=ExpertTypeId(expert_type_id),
        description=f"{expert_type_id} questions",
        role=role,
        variants=[
            ExpertVariant(ollama_model=f"{expert_type_id}:{index}", memory_gb=memory_gb)
            for index, memory_gb in enumerate(memory_gb_per_variant)
        ],
        examples_file=f"examples/{expert_type_id}.txt" if role is ExpertRole.EXPERT else None,
        avg_answer_tokens=250,
    )


def make_mvp_catalogue_types() -> list[ExpertType]:
    """The 5 MVP types with the sizes and answer lengths of catalogue/experts.yaml."""
    general = make_expert_type("general", [1.4, 2.5])
    math = make_expert_type("math", [1.0])
    code = make_expert_type("code", [1.1, 2.0]).model_copy(update={"avg_answer_tokens": 300})
    medical = make_expert_type("medical", [3.3]).model_copy(update={"avg_answer_tokens": 300})
    combiner = make_expert_type("combiner", [2.5, 4.7], role=ExpertRole.COMBINER).model_copy(
        update={"avg_answer_tokens": 300}
    )
    return [general, math, code, medical, combiner]


def make_host(
    node_id: str,
    region_id: str = "ktm",
    model_memory_gb: float = 8.0,
    tokens_per_s: float = 200.0,
    benchmark_model_memory_gb: float = 1.0,
) -> NodeProfile:
    """Build a sharing host. Speed is measured on a model of benchmark_model_memory_gb."""
    return NodeProfile(
        node_id=NodeId(node_id),
        address=f"http://{node_id}:8100",
        region_id=RegionId(region_id),
        roles=frozenset({Role.CLIENT, Role.HOST}),
        share=True,
        hardware=HardwareProfile(
            os_name="darwin",
            ram_gb=16.0,
            accelerator="metal",
            model_memory_gb=model_memory_gb,
            tokens_per_s=tokens_per_s,
            benchmark_model_memory_gb=benchmark_model_memory_gb,
        ),
    )


def make_announcement(
    node_id: str,
    expert_type_id: str,
    region_id: str = "ktm",
    queue_length: int = 0,
    tokens_per_s: float = 50.0,
) -> ExpertAnnouncement:
    """Build a host's announcement of one running expert."""
    return ExpertAnnouncement(
        node_id=NodeId(node_id),
        address=f"http://{node_id}:8100",
        region_id=RegionId(region_id),
        expert_type_id=ExpertTypeId(expert_type_id),
        ollama_model=f"{expert_type_id}:model",
        queue_length=queue_length,
        tokens_per_s=tokens_per_s,
        plan_version=1,
    )


def make_assignment(node_id: str, expert_type_id: str) -> Assignment:
    """Build one assignment."""
    return Assignment(
        node_id=NodeId(node_id),
        expert_type_id=ExpertTypeId(expert_type_id),
        ollama_model=f"{expert_type_id}:model",
    )


def make_answer(node_id: str, expert_type_id: str, text: str) -> ExpertAnswer:
    """Build one expert's answer to question q1."""
    return ExpertAnswer(
        question_id=QuestionId("q1"),
        node_id=NodeId(node_id),
        expert_type_id=ExpertTypeId(expert_type_id),
        text=text,
        output_tokens=10,
        latency_s=1.0,
    )

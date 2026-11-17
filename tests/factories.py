"""Small builders of domain objects for tests."""

from guthi.domain.models.expert_type import ExpertRole, ExpertType, ExpertVariant
from guthi.domain.models.identifiers import ExpertTypeId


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

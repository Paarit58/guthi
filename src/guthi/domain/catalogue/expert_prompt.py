"""The system prompt every expert type answers with."""

from guthi.domain.models.expert_type import ExpertType

_EXPERT_SYSTEM_PROMPT = (
    "You are an assistant specialised in {description}. "
    "Answer the question clearly and correctly. "
    "If it asks for a number or an option, end with 'Answer: <value>'."
)


def build_expert_system_prompt(expert_type: ExpertType) -> str:
    """Return the system prompt for one expert type, built from its description."""
    return _EXPERT_SYSTEM_PROMPT.format(description=expert_type.description)

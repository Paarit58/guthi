"""Build the combiner's synthesis prompt from the question and the experts' answers."""

from collections.abc import Sequence
from dataclasses import dataclass

from guthi.domain.models.identifiers import ExpertTypeId

COMBINER_SYSTEM_PROMPT = (
    "You are given a user's question and answers from several specialist assistants.\n"
    "Write the single best final answer to the question.\n"
    "- Keep information that is correct and useful; ignore anything wrong or irrelevant.\n"
    "- If the answers disagree, check their reasoning and decide which is correct.\n"
    "  Do not blend conflicting claims.\n"
    "- Do not mention the assistants or that there were several answers.\n"
    "- If the question asks for a number or an option, state it clearly at the end."
)


@dataclass(frozen=True)
class CombinerPrompt:
    """The system and user prompts sent to the combiner."""

    system_prompt: str
    user_prompt: str


def build_combiner_prompt(
    question_text: str, answers: Sequence[tuple[ExpertTypeId, str]]
) -> CombinerPrompt:
    """Return the exact prompt from how-it-works.md for these (expert type, answer) pairs."""
    parts = [f"Question: {question_text}"]
    parts += [
        f"Answer from the {expert_type_id} expert:\n{answer_text}"
        for expert_type_id, answer_text in answers
    ]
    parts.append("Write the final answer.")
    return CombinerPrompt(system_prompt=COMBINER_SYSTEM_PROMPT, user_prompt="\n\n".join(parts))

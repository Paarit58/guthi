"""Tests for the combiner prompt."""

from guthi.domain.combining.combiner_prompt import build_combiner_prompt
from guthi.domain.models.identifiers import ExpertTypeId


def test_builds_the_exact_synthesis_prompt() -> None:
    prompt = build_combiner_prompt(
        "What is 2 + 2?",
        [(ExpertTypeId("math"), "Answer: 4"), (ExpertTypeId("general"), "It is 4.")],
    )

    assert prompt.system_prompt == (
        "You are given a user's question and answers from several specialist assistants.\n"
        "Write the single best final answer to the question.\n"
        "- Keep information that is correct and useful; ignore anything wrong or irrelevant.\n"
        "- If the answers disagree, check their reasoning and decide which is correct.\n"
        "  Do not blend conflicting claims.\n"
        "- Do not mention the assistants or that there were several answers.\n"
        "- If the question asks for a number or an option, state it clearly at the end."
    )
    assert prompt.user_prompt == (
        "Question: What is 2 + 2?\n\n"
        "Answer from the math expert:\nAnswer: 4\n\n"
        "Answer from the general expert:\nIt is 4.\n\n"
        "Write the final answer."
    )

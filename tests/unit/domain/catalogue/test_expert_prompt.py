"""Tests for the expert system prompt."""

from guthi.domain.catalogue.expert_prompt import build_expert_system_prompt

from tests.factories import make_expert_type


def test_builds_prompt_from_description() -> None:
    expert_type = make_expert_type("math", [1.0])

    prompt = build_expert_system_prompt(expert_type)

    assert prompt == (
        "You are an assistant specialised in math questions. "
        "Answer the question clearly and correctly. "
        "If it asks for a number or an option, end with 'Answer: <value>'."
    )

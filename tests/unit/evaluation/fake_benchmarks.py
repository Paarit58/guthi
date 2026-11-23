"""Small fake Hugging Face splits for benchmark loader and evaluation tests."""

from typing import Any


def fetch_fake_rows(name: str, config: str | None, split: str) -> list[dict[str, Any]]:
    if name == "openai/gsm8k":
        count = 30 if split == "train" else 20
        return [
            {
                "question": f"{split} question {i}: what is {i} + {i}?",
                "answer": f"... #### {2 * i:,}",
            }
            for i in range(count)
        ]
    if name == "cais/mmlu":
        subjects = ["world_religions", "anatomy", "college_mathematics", "marketing"]
        count = {"validation": 16, "dev": 8, "test": 40}[split]
        return [
            {
                "question": f"{split} mmlu {i}?",
                "subject": subjects[i % len(subjects)],
                "choices": ["w", "x", "y", "z"],
                "answer": i % 4,
            }
            for i in range(count)
        ]
    if name == "openlifescienceai/medmcqa":
        return [
            {
                "id": f"m{i}",
                "question": f"med {i}?",
                "opa": "a",
                "opb": "b",
                "opc": "c",
                "opd": "d",
                "cop": (i % 4) if i % 7 else -1,
            }
            for i in range(40)
        ]
    raise KeyError(name)


def fetch_fake_rows_with_new_sets(
    name: str, config: str | None, split: str
) -> list[dict[str, Any]]:
    """Adds fake ARC and BIG-Bench Hard rows to fetch_fake_rows."""
    if name == "allenai/ai2_arc":
        count = {"train": 10, "validation": 6, "test": 12}[split]
        rows = [
            {
                "id": f"arc-{split}-{i}",
                "question": f"arc {split} {i}?",
                "choices": {"label": ["A", "B", "C", "D"], "text": ["w", "x", "y", "z"]},
                "answerKey": "B",
            }
            for i in range(count)
        ]
        rows.append(
            {
                "id": "five",
                "question": "five options?",
                "choices": {"label": list("ABCDE"), "text": list("vwxyz")},
                "answerKey": "A",
            }
        )
        rows.append(
            {
                "id": "numeric",
                "question": "numeric labels?",
                "choices": {"label": ["1", "2", "3", "4"], "text": list("wxyz")},
                "answerKey": "3",
            }
        )
        return rows
    if name == "lukaemon/bbh":
        target = (
            "7"
            if config in ("object_counting", "multistep_arithmetic_two")
            else "(B)"
            if config == "date_understanding"
            else "Yes"
        )
        return [{"input": f"{config} question {i}", "target": target} for i in range(4)]
    return fetch_fake_rows(name, config, split)

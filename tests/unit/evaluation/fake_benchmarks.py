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

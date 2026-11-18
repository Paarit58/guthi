"""Load the benchmark questions: calibration and test samples per set, with stable ids.

- gsm8k (math, numbers): calibration from GSM8K train, test from GSM8K test.
- general (options): MMLU general subjects; calibration from validation and dev, test from test.
- medical (options): calibration from MMLU medical validation and dev plus half of MedMCQA
  validation; test from MMLU medical test plus the other half of MedMCQA validation.

MedMCQA publishes no answers for its test split, so its validation split is divided in two
halves by question id (decisions D43). Samples use a fixed seed and never overlap.
"""

import hashlib
import re
from collections.abc import Callable, Iterable
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from guthi.config.evaluation_settings import EvaluationSettings
from guthi.domain.combining.answer_extractor import AnswerKind
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId

Split = Literal["calibration", "test"]
FetchRows = Callable[[str, str | None, str], list[dict[str, Any]]]

OPTION_LETTERS = "ABCD"
MMLU_MEDICAL_SUBJECTS = frozenset(
    {
        "anatomy",
        "clinical_knowledge",
        "college_medicine",
        "medical_genetics",
        "nutrition",
        "professional_medicine",
        "virology",
    }
)
# Mathematics is the math expert's job (GSM8K), so these are left out of the general set.
MMLU_MATH_SUBJECTS = frozenset(
    {
        "abstract_algebra",
        "college_mathematics",
        "elementary_mathematics",
        "high_school_mathematics",
        "high_school_statistics",
    }
)


class BenchmarkQuestion(BaseModel):
    """One question with its correct answer and the expert type it targets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: QuestionId = Field(min_length=1)
    benchmark: str  # gsm8k | mmlu | medmcqa
    question_set: str  # gsm8k | general | medical
    expert_type_id: ExpertTypeId  # the type this set targets
    split: Split
    text: str = Field(min_length=1)  # the user prompt, options included
    answer_kind: AnswerKind
    correct_answer: str  # a number or a letter


class BenchmarkLoader:
    """Builds the samples; fetch_rows(dataset, config, split) can be replaced in tests."""

    def __init__(self, settings: EvaluationSettings, fetch_rows: FetchRows | None = None) -> None:
        self._settings = settings
        self._fetch_rows = fetch_rows or _fetch_with_datasets

    def load_questions(self) -> list[BenchmarkQuestion]:
        """Return every set's calibration and test sample."""
        return [*self._load_gsm8k(), *self._load_general(), *self._load_medical()]

    def _load_gsm8k(self) -> list[BenchmarkQuestion]:
        def convert(rows: list[dict[str, Any]], split_name: str) -> list[BenchmarkQuestion]:
            return [
                _make_question(
                    "gsm8k",
                    f"{split_name}:{index}",
                    "gsm8k",
                    "math",
                    row["question"],
                    AnswerKind.NUMBER,
                    parse_gsm8k_answer(row["answer"]),
                )
                for index, row in enumerate(rows)
            ]

        calibration_pool = convert(self._fetch_rows("openai/gsm8k", "main", "train"), "train")
        test_pool = convert(self._fetch_rows("openai/gsm8k", "main", "test"), "test")
        return self._sample("gsm8k", calibration_pool, test_pool)

    def _load_general(self) -> list[BenchmarkQuestion]:
        def is_general(subject: str) -> bool:
            return subject not in MMLU_MEDICAL_SUBJECTS and subject not in MMLU_MATH_SUBJECTS

        calibration_pool = [
            *self._load_mmlu("validation", "general", "general", is_general),
            *self._load_mmlu("dev", "general", "general", is_general),
        ]
        test_pool = self._load_mmlu("test", "general", "general", is_general)
        return self._sample("general", calibration_pool, test_pool)

    def _load_medical(self) -> list[BenchmarkQuestion]:
        def is_medical(subject: str) -> bool:
            return subject in MMLU_MEDICAL_SUBJECTS

        medmcqa = [
            _make_question(
                "medmcqa",
                str(row["id"]),
                "medical",
                "medical",
                format_multiple_choice(
                    row["question"], [row["opa"], row["opb"], row["opc"], row["opd"]]
                ),
                AnswerKind.OPTION,
                OPTION_LETTERS[int(row["cop"])],
            )
            for row in self._fetch_rows("openlifescienceai/medmcqa", None, "validation")
            if 0 <= int(row["cop"]) < len(OPTION_LETTERS)
        ]
        medmcqa_calibration = [q for q in medmcqa if _is_first_half(q.question_id)]
        medmcqa_test = [q for q in medmcqa if not _is_first_half(q.question_id)]
        calibration_pool = [
            *self._load_mmlu("validation", "medical", "medical", is_medical),
            *self._load_mmlu("dev", "medical", "medical", is_medical),
            *medmcqa_calibration,
        ]
        test_pool = [*self._load_mmlu("test", "medical", "medical", is_medical), *medmcqa_test]
        return self._sample("medical", calibration_pool, test_pool)

    def _load_mmlu(
        self,
        split_name: str,
        question_set: str,
        expert_type_id: str,
        is_wanted: Callable[[str], bool],
    ) -> list[BenchmarkQuestion]:
        rows = self._fetch_rows("cais/mmlu", "all", split_name)
        return [
            _make_question(
                "mmlu",
                f"{split_name}:{row['subject']}:{index}",
                question_set,
                expert_type_id,
                format_multiple_choice(row["question"], list(row["choices"])),
                AnswerKind.OPTION,
                OPTION_LETTERS[int(row["answer"])],
            )
            for index, row in enumerate(rows)
            if is_wanted(str(row["subject"])) and len(row["choices"]) == len(OPTION_LETTERS)
        ]

    def _sample(
        self,
        question_set: str,
        calibration_pool: list[BenchmarkQuestion],
        test_pool: list[BenchmarkQuestion],
    ) -> list[BenchmarkQuestion]:
        """Draw both samples with the fixed seed; drop any test question seen in calibration."""
        offset = int(hashlib.sha256(question_set.encode()).hexdigest()[:8], 16)
        generator = np.random.default_rng(self._settings.seed + offset)
        calibration = _draw(generator, calibration_pool, self._settings.calibration_per_set)
        calibration_ids = {q.question_id for q in calibration}
        test = _draw(
            generator,
            [q for q in test_pool if q.question_id not in calibration_ids],
            self._settings.test_per_set,
        )
        return [
            *(q.model_copy(update={"split": "calibration"}) for q in calibration),
            *(q.model_copy(update={"split": "test"}) for q in test),
        ]


def parse_gsm8k_answer(answer: str) -> str:
    """The number after '####' in a GSM8K solution, without thousands separators."""
    final = answer.rsplit("####", 1)[-1].strip()
    return re.sub(r"[,\s$]", "", final)


def format_multiple_choice(question: str, choices: Iterable[str]) -> str:
    """The question followed by 'A. ...' to 'D. ...' lines."""
    lines = [question.strip()]
    lines += [
        f"{letter}. {str(choice).strip()}"
        for letter, choice in zip(OPTION_LETTERS, choices, strict=False)
    ]
    return "\n".join(lines)


def build_question_id(benchmark: str, source_id: str) -> QuestionId:
    """A stable id: the same question always gets the same id."""
    return QuestionId(hashlib.sha256(f"{benchmark}:{source_id}".encode()).hexdigest()[:16])


def _make_question(
    benchmark: str,
    source_id: str,
    question_set: str,
    expert_type_id: str,
    text: str,
    answer_kind: AnswerKind,
    correct_answer: str,
) -> BenchmarkQuestion:
    return BenchmarkQuestion(
        question_id=build_question_id(benchmark, source_id),
        benchmark=benchmark,
        question_set=question_set,
        expert_type_id=ExpertTypeId(expert_type_id),
        split="test",  # set by sampling
        text=text,
        answer_kind=answer_kind,
        correct_answer=correct_answer,
    )


def _is_first_half(question_id: str) -> bool:
    return int(question_id[-1], 16) % 2 == 0


def _draw(
    generator: np.random.Generator, pool: list[BenchmarkQuestion], count: int
) -> list[BenchmarkQuestion]:
    unique = list({q.question_id: q for q in pool}.values())
    if len(unique) <= count:
        return unique
    indexes = generator.choice(len(unique), size=count, replace=False)
    return [unique[int(i)] for i in sorted(indexes)]


def _fetch_with_datasets(name: str, config: str | None, split: str) -> list[dict[str, Any]]:
    """Download one split from Hugging Face (needs the sim extra)."""
    from datasets import load_dataset

    dataset = load_dataset(name, config, split=split)
    return [dict(row) for row in dataset]

"""Synthetic traces for simulator tests and timing checks. Never used for results."""

from itertools import combinations
from pathlib import Path

import numpy as np

from guthi.config.settings_loader import load_expert_catalogue
from guthi.domain.combining.answer_extractor import AnswerKind
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.domain.models.trace_record import TraceRecord
from guthi.evaluation.benchmark_loader import BenchmarkQuestion
from guthi.evaluation.trace_store import TraceStore

SETS = {"gsm8k": "math", "general": "general", "medical": "medical"}


def write_synthetic_traces(
    directory: Path,
    catalogue_file: Path,
    questions_per_set: int = 20,
    seed: int = 0,
    combiner_recorded_share: float = 0.7,
) -> TraceStore:
    """Questions, expert traces for every variant, matching scores and some combiner traces."""
    generator = np.random.default_rng(seed)
    catalogue = load_expert_catalogue(catalogue_file)
    store = TraceStore(directory)
    questions = [
        BenchmarkQuestion(
            question_id=QuestionId(f"{name}-{index}"),
            benchmark=name,
            question_set=name,
            expert_type_id=ExpertTypeId(target),
            split="test" if index % 4 else "calibration",
            text=f"{name} question {index}",
            answer_kind=AnswerKind.NUMBER,
            correct_answer=str(index),
        )
        for name, target in SETS.items()
        for index in range(questions_per_set)
    ]
    store.save_questions(questions)
    answers: dict[tuple[ExpertTypeId, QuestionId], TraceRecord] = {}
    for expert_type in catalogue.list_experts():
        for variant in expert_type.variants:
            for question in questions:
                accuracy = 0.75 if question.expert_type_id == expert_type.expert_type_id else 0.4
                is_correct = bool(generator.random() < accuracy)
                value = (
                    question.correct_answer if is_correct else str(int(question.correct_answer) + 1)
                )
                record = TraceRecord(
                    question_id=question.question_id,
                    benchmark=question.benchmark,
                    expert_type_id=expert_type.expert_type_id,
                    ollama_model=variant.ollama_model,
                    text=f"Working.\nAnswer: {value}",
                    is_correct=is_correct,
                    prompt_tokens=60,
                    output_tokens=200,
                    compute_s=2.0 * variant.memory_gb,  # 100 tokens/s on a 1 GB model
                )
                store.append_expert_record(record)
                if variant == expert_type.variants[0]:
                    answers[(expert_type.expert_type_id, question.question_id)] = record
    rows = []
    for question in questions:
        for expert_type in catalogue.list_experts():
            is_target = expert_type.expert_type_id == question.expert_type_id
            score = (
                0.62 + 0.05 * generator.random() if is_target else 0.3 + 0.2 * generator.random()
            )
            rows.append(
                {
                    "question_id": question.question_id,
                    "split": question.split,
                    "question_set": question.question_set,
                    "target_expert_type_id": question.expert_type_id,
                    "expert_type_id": expert_type.expert_type_id,
                    "score": score,
                }
            )
    store.save_matching_scores(rows)
    expert_ids = [t.expert_type_id for t in catalogue.list_experts()]
    for combiner in catalogue.list_combiners():
        for variant in combiner.variants:
            for question in questions:
                for size in (2, 3):
                    for team in combinations(expert_ids, size):
                        if generator.random() > combiner_recorded_share:
                            continue  # left unrecorded: the simulator must mark it assumed
                        any_right = any(answers[(t, question.question_id)].is_correct for t in team)
                        store.append_combiner_record(
                            TraceRecord(
                                question_id=question.question_id,
                                benchmark=question.benchmark,
                                expert_type_id=ExpertTypeId("combiner"),
                                ollama_model=variant.ollama_model,
                                text="Answer: x",
                                is_correct=any_right and generator.random() < 0.85,
                                prompt_tokens=600,
                                output_tokens=150,
                                compute_s=1.5 * variant.memory_gb,
                                combined_expert_type_ids=list(team),
                            )
                        )
    return store

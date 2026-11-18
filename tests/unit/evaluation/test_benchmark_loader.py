"""Tests for BenchmarkLoader with fake dataset rows."""

from guthi.config.evaluation_settings import EvaluationSettings
from guthi.domain.combining.answer_extractor import AnswerKind
from guthi.evaluation.benchmark_loader import (
    BenchmarkLoader,
    build_question_id,
    format_multiple_choice,
    parse_gsm8k_answer,
)

from tests.unit.evaluation.fake_benchmarks import fetch_fake_rows

SETTINGS = EvaluationSettings(calibration_per_set=5, test_per_set=8)


def load() -> list:  # type: ignore[type-arg]
    return BenchmarkLoader(SETTINGS, fetch_fake_rows).load_questions()


def test_samples_each_set_with_fixed_sizes() -> None:
    questions = load()

    for question_set in ("gsm8k", "general", "medical"):
        calibration = [
            q for q in questions if q.question_set == question_set and q.split == "calibration"
        ]
        test = [q for q in questions if q.question_set == question_set and q.split == "test"]
        assert (len(calibration), len(test)) == (5, 8), question_set


def test_same_seed_gives_same_questions_and_ids_are_stable() -> None:
    assert [q.question_id for q in load()] == [q.question_id for q in load()]
    assert build_question_id("gsm8k", "test:3") == build_question_id("gsm8k", "test:3")


def test_calibration_and_test_never_overlap() -> None:
    questions = load()
    calibration = {q.question_id for q in questions if q.split == "calibration"}
    test = {q.question_id for q in questions if q.split == "test"}

    assert not calibration & test


def test_general_set_excludes_medical_and_math_subjects() -> None:
    general = [q for q in load() if q.question_set == "general"]

    assert all(q.benchmark == "mmlu" and q.expert_type_id == "general" for q in general)
    texts = " ".join(q.text for q in general)
    assert "mmlu" in texts
    for q in general:
        index = int(q.text.split("?")[0].rsplit(" ", 1)[-1])
        assert index % 4 in (0, 3)  # world_religions and marketing only


def test_medical_set_skips_medmcqa_rows_without_answer() -> None:
    medical = [q for q in load() if q.question_set == "medical"]

    assert all(q.answer_kind is AnswerKind.OPTION and q.correct_answer in "ABCD" for q in medical)
    assert {q.benchmark for q in medical} <= {"mmlu", "medmcqa"}


def test_parses_gsm8k_answers_and_formats_options() -> None:
    assert parse_gsm8k_answer("He pays 3 x 6 = 18.\n#### 1,018") == "1018"
    assert format_multiple_choice("Which?", ["red", "green", "blue", "grey"]) == (
        "Which?\nA. red\nB. green\nC. blue\nD. grey"
    )

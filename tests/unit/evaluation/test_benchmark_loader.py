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


def test_adds_arc_and_big_bench_hard_when_configured() -> None:
    from tests.unit.evaluation.fake_benchmarks import fetch_fake_rows_with_new_sets

    settings = EvaluationSettings(
        calibration_per_set=5,
        test_per_set=8,
        question_sets=["general", "logic"],
        is_arc_included=True,
    )
    questions = BenchmarkLoader(settings, fetch_fake_rows_with_new_sets).load_questions()

    general = [q for q in questions if q.question_set == "general"]
    arc = [q for q in general if q.benchmark == "arc"]
    assert all(q.correct_answer in "ABCD" for q in arc)
    assert not any(q.text.startswith("five options") for q in arc)  # 5 options are skipped
    logic = [q for q in questions if q.question_set == "logic"]
    assert {q.split for q in logic} == {"calibration", "test"}
    kinds = {(q.question_id, q.answer_kind) for q in logic}
    assert all(k in (AnswerKind.NUMBER, AnswerKind.LABEL) for _, k in kinds)
    assert all("End with 'Answer:" in q.text for q in logic)
    assert not {q.question_id for q in logic if q.split == "calibration"} & {
        q.question_id for q in logic if q.split == "test"
    }

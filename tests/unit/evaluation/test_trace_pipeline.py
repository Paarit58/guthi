"""Tests for TraceCollector, TraceStore and the trace report with recorded answers."""

from pathlib import Path

import pytest

from guthi.adapters.embedder.hashing_embedder import HashingEmbedder
from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.combining.answer_extractor import AnswerKind
from guthi.domain.models.expert_type import ExpertRole
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.domain.models.trace_record import TraceRecord
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule
from guthi.evaluation.benchmark_loader import BenchmarkQuestion
from guthi.evaluation.trace_collector import TraceCollector
from guthi.evaluation.trace_report import (
    RuleCheck,
    build_trace_report,
    check_selection_rules,
    recommend_selection_rule,
)
from guthi.evaluation.trace_store import TraceStore
from guthi.ports.model_server import GenerateResult

from tests.factories import make_expert_type
from tests.fakes import FakeClock

QUESTION = BenchmarkQuestion(
    question_id=QuestionId("q1"),
    benchmark="gsm8k",
    question_set="gsm8k",
    expert_type_id=ExpertTypeId("math"),
    split="test",
    text="What is 12 x 13.5?",
    answer_kind=AnswerKind.NUMBER,
    correct_answer="162",
)


def result(text: str) -> GenerateResult:
    return GenerateResult(text=text, prompt_tokens=10, output_tokens=20, compute_s=0.5)


@pytest.fixture
def catalogue() -> ExpertCatalogue:
    return ExpertCatalogue(
        [
            make_expert_type("general", [1.4]),
            make_expert_type("math", [1.0]),
            make_expert_type("combiner", [2.5], role=ExpertRole.COMBINER),
        ]
    )


@pytest.fixture
def model_server() -> ReplayModelServer:
    recordings = {
        ("math:0", QUESTION.text): result("12 x 13.5 = 162\nAnswer: 162"),
        ("general:0", QUESTION.text): result("About 160.\nAnswer: 160"),
    }
    return ReplayModelServer(recordings, FakeClock(), default_result=result("Answer: 162"))


async def test_collects_resumably_and_runs_the_combiner_on_disagreement(
    tmp_path: Path, catalogue: ExpertCatalogue, model_server: ReplayModelServer
) -> None:
    store = TraceStore(tmp_path)
    store.save_questions([QUESTION])
    collector = TraceCollector(catalogue, model_server, store, safety_cap_tokens=256)

    assert await collector.collect_expert_traces([QUESTION]) == 2
    assert await collector.collect_expert_traces([QUESTION]) == 0  # resumed: nothing new
    assert store.load_expert_records("math:0")[0].is_correct
    assert not store.load_expert_records("general:0")[0].is_correct

    embedder = HashingEmbedder()
    vectors = {
        ExpertTypeId("math"): (await embedder.embed(["what is 12 x 13.5"]))[0],
        ExpertTypeId("general"): (await embedder.embed(["capital of nepal"]))[0],
    }
    scores = await collector.collect_matching_scores([QUESTION], embedder, vectors)
    assert {row["expert_type_id"] for row in scores} == {"math", "general"}

    selector = ExpertSelector(SelectionRule.RATIO, selection_ratio=0.8, selection_gap=0.05)
    assert await collector.collect_combiner_traces([QUESTION], selector) == 1
    assert await collector.collect_combiner_traces([QUESTION], selector) == 0
    combined = store.load_combiner_records("combiner:0")[0]
    assert sorted(combined.combined_expert_type_ids) == ["general", "math"]
    assert combined.is_correct

    report = build_trace_report(store, catalogue, selector)
    assert "| math:0 |" in report
    assert "## E1" in report
    assert store.export_parquet()


def test_recommends_the_rule_that_keeps_the_target_within_two_types() -> None:
    checks = [
        RuleCheck(SelectionRule.RATIO, 0.7, 0.99, 2.8, 0.8),  # too many types
        RuleCheck(SelectionRule.RATIO, 0.9, 0.90, 1.9, 0.1),
        RuleCheck(SelectionRule.GAP, 0.05, 0.90, 1.7, 0.05),
        RuleCheck(SelectionRule.GAP, 0.01, 0.70, 1.2, 0.0),
    ]

    best = recommend_selection_rule(checks)

    assert best is not None
    assert (best.rule, best.value) == (SelectionRule.GAP, 0.05)


def test_checks_rules_on_calibration_questions_only() -> None:
    calibration = QUESTION.model_copy(update={"split": "calibration"})
    scores = {"q1": {ExpertTypeId("math"): 0.8, ExpertTypeId("general"): 0.79}}

    checks = check_selection_rules([calibration, QUESTION], scores)

    assert checks
    assert all(c.target_kept_share == 1.0 for c in checks)


def test_baseline_answers_the_first_test_questions_of_each_area() -> None:
    from guthi.evaluation.trace_collector import select_baseline_questions

    questions = [
        QUESTION.model_copy(
            update={"question_id": QuestionId(f"{s}{i}"), "question_set": s, "split": split}
        )
        for s in ("gsm8k", "general")
        for i, split in enumerate(["calibration", "test", "test", "test"])
    ]

    chosen = select_baseline_questions(questions, per_set=2)

    assert [q.question_id for q in chosen] == ["gsm8k1", "gsm8k2", "general1", "general2"]
    assert len(select_baseline_questions(questions, per_set=None)) == 6


def test_counts_answers_still_missing_per_model(tmp_path: Path) -> None:
    from guthi.evaluation.trace_collector import count_missing_answers

    store = TraceStore(tmp_path)
    other = QUESTION.model_copy(update={"question_id": QuestionId("q2")})
    store.append_expert_record(
        TraceRecord(
            question_id=QUESTION.question_id,
            benchmark="gsm8k",
            expert_type_id=ExpertTypeId("math"),
            ollama_model="math:0",
            text="Answer: 162",
            is_correct=True,
            prompt_tokens=1,
            output_tokens=1,
            compute_s=1.0,
        )
    )

    missing = count_missing_answers(store, {"math:0": [QUESTION, other], "big:14b": [other]})

    assert missing == {"math:0": 1, "big:14b": 1}


class FailingServer(ReplayModelServer):
    def __init__(self, status_code: int | None) -> None:
        super().__init__({}, FakeClock())
        self.status_code = status_code

    async def generate(self, *args, **kwargs) -> GenerateResult:  # type: ignore[no-untyped-def]
        from guthi.domain.errors import ModelServerError

        raise ModelServerError("prediction aborted, token repeat limit reached", self.status_code)


async def test_records_a_model_failure_as_a_wrong_answer(
    tmp_path: Path, catalogue: ExpertCatalogue
) -> None:
    store = TraceStore(tmp_path)
    collector = TraceCollector(
        catalogue, FailingServer(status_code=500), store, safety_cap_tokens=64
    )

    assert await collector.collect_expert_traces([QUESTION], ["math:0"]) == 1

    record = store.load_expert_records("math:0")[0]
    assert not record.is_correct
    assert record.text.startswith("[no answer:")


async def test_skips_an_unreachable_server_so_the_next_run_retries(
    tmp_path: Path, catalogue: ExpertCatalogue
) -> None:
    store = TraceStore(tmp_path)
    collector = TraceCollector(
        catalogue, FailingServer(status_code=None), store, safety_cap_tokens=64
    )

    assert await collector.collect_expert_traces([QUESTION], ["math:0"]) == 0
    assert store.load_expert_records("math:0") == []

"""Step 9: one short experiment with real node processes and benchmark questions
(marked emulation)."""

from pathlib import Path

import pytest
import yaml

from guthi.domain.combining.answer_extractor import AnswerKind
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.evaluation.benchmark_loader import BenchmarkQuestion
from guthi.evaluation.experiment_runner import ExperimentRunner
from guthi.evaluation.trace_store import TraceStore

pytestmark = pytest.mark.emulation

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


async def test_runs_a_scenario_with_benchmark_questions(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    store = TraceStore(tmp_path / "traces")
    store.save_questions(
        [
            BenchmarkQuestion(
                question_id=QuestionId(f"q{i}"),
                benchmark="gsm8k",
                question_set="gsm8k",
                expert_type_id=ExpertTypeId("math"),
                split="test",
                text=f"What is {i} + {i}?",
                answer_kind=AnswerKind.NUMBER,
                correct_answer=str(2 * i),
            )
            for i in range(30)
        ]
    )
    scenario = yaml.safe_load((REPOSITORY_ROOT / "configs/scenarios/emulation_ci.yaml").read_text())
    scenario["duration_s"] = 45
    scenario["workload"]["question_source"] = "benchmark_test"
    scenario_file = tmp_path / "experiment_ci.yaml"
    scenario_file.write_text(yaml.safe_dump(scenario), "utf-8")

    runner = ExperimentRunner(
        scenario_file, tmp_path / "experiments", store.directory, seed_count=1
    )
    metrics = await runner.run()

    seed = metrics["per_seed"][0]
    assert seed["questions_reached"] > 5
    assert seed["accuracy"] is not None
    assert (runner.experiment_directory / "results.parquet").exists()

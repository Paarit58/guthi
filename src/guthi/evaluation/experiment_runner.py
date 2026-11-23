"""Run one emulation scenario with benchmark test questions, once per seed, and score it.

data/experiments/<experiment_id>/
  scenarios/seed-<n>.yaml   the scenario as run, per seed
  runs/<run_id>/            the launcher's run folders
  results.parquet           one row per question and seed (answer, correct, latency, ...)
  metrics.json              metrics per seed, their mean and spread, and the scenario facts
"""

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from guthi.config.settings_loader import load_expert_catalogue, load_scenario_settings
from guthi.domain.models.identifiers import QuestionId
from guthi.emulation.swarm_launcher import SwarmLauncher, WorkloadQuestion
from guthi.evaluation.answer_scorer import AnswerScorer
from guthi.evaluation.benchmark_loader import BenchmarkQuestion
from guthi.evaluation.metrics import compute_metrics, summarise_seeds
from guthi.evaluation.trace_store import TraceStore

DEFAULT_SEED_COUNT = 3


class ExperimentRunner:
    """One configuration, repeated with 3 seeds (scenario seed, +1, +2)."""

    def __init__(
        self,
        scenario_file: Path,
        experiments_directory: Path = Path("data/experiments"),
        traces_directory: Path = Path("data/traces"),
        seed_count: int = DEFAULT_SEED_COUNT,
    ) -> None:
        self._scenario_file = scenario_file
        self._scenario = load_scenario_settings(scenario_file)
        self._traces_directory = traces_directory
        self._seed_count = seed_count
        experiment_id = time.strftime("%Y%m%d-%H%M%S") + "-" + scenario_file.stem
        self.experiment_directory = experiments_directory / experiment_id

    async def run(self) -> dict[str, Any]:
        """Run every seed; write results.parquet and metrics.json; return the metrics."""
        questions = [
            q for q in TraceStore(self._traces_directory).load_questions() if q.split == "test"
        ]
        if not questions:
            raise ValueError(
                f"no benchmark test questions in {self._traces_directory}; "
                "run `guthi evaluate questions` (or `guthi evaluate traces`) first"
            )
        by_id = {q.question_id: q for q in questions}
        workload = [WorkloadQuestion(question_id=q.question_id, text=q.text) for q in questions]
        rows: list[dict[str, Any]] = []
        per_seed: list[dict[str, Any]] = []
        for offset in range(self._seed_count):
            seed = self._scenario.seed + offset
            launcher = SwarmLauncher(
                self._write_seed_scenario(seed),
                runs_directory=self.experiment_directory / "runs",
                workload_questions=workload,
            )
            await launcher.run()
            seed_rows = score_run(launcher.run_directory, by_id, seed, self._scenario_file.stem)
            rows += seed_rows
            per_seed.append(
                {"seed": seed} | compute_metrics(seed_rows, self._scenario.routing.deadline_s)
            )
        metrics = {
            "label": self._scenario_file.stem,
            "scenario_file": str(self._scenario_file),
            "facts": self._describe_scenario(),
            "per_seed": per_seed,
            "summary": summarise_seeds(per_seed),
        }
        self._write_results(rows, metrics)
        return metrics

    def _write_seed_scenario(self, seed: int) -> Path:
        values = yaml.safe_load(self._scenario_file.read_text("utf-8"))
        values["seed"] = seed
        seed_file = self.experiment_directory / "scenarios" / f"seed-{seed}.yaml"
        seed_file.parent.mkdir(parents=True, exist_ok=True)
        seed_file.write_text(yaml.safe_dump(values, sort_keys=False), "utf-8")
        return seed_file

    def _describe_scenario(self) -> dict[str, Any]:
        scenario = self._scenario
        catalogue = load_expert_catalogue(scenario.catalogue_file)
        return {
            "deadline_s": scenario.routing.deadline_s,
            "delay_multiplier": scenario.network.delay_multiplier,
            "offline_share": scenario.churn.offline_share,
            "is_single_model": len(catalogue.list_experts()) == 1,
            "node_count": sum(group.count for group in scenario.nodes),
            "placement_policy": scenario.placement.policy,
            "min_expert_types": scenario.routing.min_expert_types,
            "catalogue_file": scenario.catalogue_file.as_posix(),
        }

    def _write_results(self, rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
        import pandas as pd

        self.experiment_directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(self.experiment_directory / "results.parquet", index=False)
        (self.experiment_directory / "metrics.json").write_text(
            json.dumps(metrics, indent=2), "utf-8"
        )


def score_run(
    run_directory: Path, questions: dict[QuestionId, BenchmarkQuestion], seed: int, label: str
) -> list[dict[str, Any]]:
    """Join one run's answers with the correct answers and the experts' output tokens."""
    scorer = AnswerScorer()
    tokens = _sum_output_tokens(run_directory / "events.jsonl")
    rows = []
    for result in _read_json_lines(run_directory / "results.jsonl"):
        question = questions.get(QuestionId(str(result.get("benchmark_question_id", ""))))
        if question is None:
            continue
        is_answered = result.get("status") == "answered"
        rows.append(
            {
                "experiment": label,
                "seed": seed,
                "benchmark_question_id": question.question_id,
                "question_set": question.question_set,
                "region_id": result.get("region_id"),
                "node": result.get("node"),
                "status": result.get("status"),
                "method": result.get("method"),
                "text": result.get("text"),
                "is_correct": is_answered
                and scorer.is_correct(
                    str(result.get("text", "")), question.answer_kind, question.correct_answer
                ),
                "latency_s": result.get("latency_s"),
                "experts_asked": result.get("experts_asked") or [],
                "experts_answered": result.get("experts_answered") or [],
                "output_tokens": tokens.get(str(result.get("question_id")), 0),
            }
        )
    return rows


def _sum_output_tokens(events_file: Path) -> dict[str, int]:
    """Output tokens per client question, summed over its experts and the combiner."""
    totals: dict[str, int] = defaultdict(int)
    for event in _read_json_lines(events_file):
        if event.get("event") == "host.request.answered":
            totals[str(event.get("question_id"))] += int(event.get("output_tokens", 0))
    return totals


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]

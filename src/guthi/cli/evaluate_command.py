"""guthi evaluate: benchmark questions, traces, the trace report, experiments and charts."""

import asyncio
import json
from pathlib import Path
from typing import Annotated

import httpx
import typer

from guthi.adapters.embedder.hashing_embedder import HashingEmbedder
from guthi.adapters.embedder.sentence_transformer_embedder import SentenceTransformerEmbedder
from guthi.adapters.model_server.ollama_model_server import OllamaModelServer
from guthi.config.evaluation_settings import EvaluationSettings
from guthi.config.settings_loader import (
    load_evaluation_settings,
    load_example_questions,
    load_expert_catalogue,
)
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule
from guthi.evaluation.benchmark_loader import BenchmarkLoader, BenchmarkQuestion
from guthi.evaluation.experiment_runner import DEFAULT_SEED_COUNT, ExperimentRunner
from guthi.evaluation.result_plots import load_experiments, plot_experiments
from guthi.evaluation.trace_collector import TraceCollector
from guthi.evaluation.trace_report import build_trace_report
from guthi.evaluation.trace_store import TraceStore
from guthi.observability.logging_setup import configure_logging
from guthi.ports.embedder import Embedder
from guthi.services.node.expert_vector_builder import build_expert_vectors

DEFAULT_EVALUATION_FILE = Path("configs/evaluation.yaml")
DEFAULT_EXPERIMENTS_DIRECTORY = Path("data/experiments")

evaluate_app = typer.Typer(name="evaluate", help="Benchmarks, traces, experiments and charts.")

ConfigOption = Annotated[Path, typer.Option("--config", help="Evaluation settings YAML.")]


@evaluate_app.command(name="questions")
def sample_questions(config: ConfigOption = DEFAULT_EVALUATION_FILE) -> None:
    """Download the benchmarks and save the calibration and test samples (no models needed)."""
    configure_logging("INFO", "evaluate")
    settings = load_evaluation_settings(config)
    questions = _load_or_sample_questions(settings, TraceStore(settings.traces_directory))
    typer.echo(f"{len(questions)} questions in {settings.traces_directory}")


@evaluate_app.command(name="traces")
def collect_traces(config: ConfigOption = DEFAULT_EVALUATION_FILE) -> None:
    """Record every model on every question (resumable), the matching check and combiner traces."""
    configure_logging("INFO", "evaluate")
    settings = load_evaluation_settings(config)
    asyncio.run(_collect_traces(settings))
    _write_report(settings)


@evaluate_app.command(name="report")
def write_report(config: ConfigOption = DEFAULT_EVALUATION_FILE) -> None:
    """Write data/reports/traces.md from the recorded traces."""
    _write_report(load_evaluation_settings(config))


@evaluate_app.command(name="run")
def run_experiment(
    scenario: Annotated[
        Path,
        typer.Argument(
            help="Scenario YAML, e.g. configs/scenarios/experiments/e2_swarm_no_churn.yaml."
        ),
    ],
    seeds: Annotated[int, typer.Option(help="How many seeds to run.")] = DEFAULT_SEED_COUNT,
    config: ConfigOption = DEFAULT_EVALUATION_FILE,
) -> None:
    """Run one experiment with benchmark test questions and save its results."""
    configure_logging("INFO", "evaluate")
    settings = load_evaluation_settings(config)
    runner = ExperimentRunner(
        scenario, DEFAULT_EXPERIMENTS_DIRECTORY, settings.traces_directory, seed_count=seeds
    )
    typer.echo(f"guthi evaluate run: writing {runner.experiment_directory}")
    metrics = asyncio.run(runner.run())
    typer.echo(json.dumps(metrics["summary"], indent=2))


@evaluate_app.command(name="plot")
def plot_results(
    run_ids: Annotated[list[str], typer.Argument(help="Experiment ids under data/experiments.")],
    output: Annotated[Path, typer.Option(help="Where the charts go.")] = Path(
        "data/reports/charts"
    ),
) -> None:
    """Draw the result charts for these experiments."""
    directories = [DEFAULT_EXPERIMENTS_DIRECTORY / run_id for run_id in run_ids]
    missing = [d for d in directories if not (d / "metrics.json").exists()]
    if missing:
        raise typer.BadParameter(f"no metrics.json in: {', '.join(map(str, missing))}")
    for path in plot_experiments(load_experiments(directories), output):
        typer.echo(str(path))


def _load_or_sample_questions(
    settings: EvaluationSettings, store: TraceStore
) -> list[BenchmarkQuestion]:
    """The saved sample if there is one (so reruns use the same questions), else a new one."""
    questions = store.load_questions()
    if not questions:
        questions = BenchmarkLoader(settings).load_questions()
        store.save_questions(questions)
    return questions


async def _collect_traces(settings: EvaluationSettings) -> None:
    catalogue = load_expert_catalogue(settings.catalogue_file)
    store = TraceStore(settings.traces_directory)
    questions = _load_or_sample_questions(settings, store)
    async with httpx.AsyncClient() as client:
        collector = TraceCollector(
            catalogue,
            OllamaModelServer(client, settings.ollama_url),
            store,
            settings.safety_cap_tokens,
        )
        await collector.collect_expert_traces(questions)
        embedder: Embedder = (
            HashingEmbedder()
            if settings.embedder_kind == "hashing"
            else SentenceTransformerEmbedder()
        )
        examples = {
            t.expert_type_id: load_example_questions(settings.catalogue_file, t)
            for t in catalogue.list_experts()
        }
        vectors = await build_expert_vectors(embedder, examples)
        await collector.collect_matching_scores(questions, embedder, vectors)
        for split in settings.combiner_splits:
            await collector.collect_combiner_traces(
                [q for q in questions if q.split == split], _create_selector(settings)
            )
    store.export_parquet()


def _write_report(settings: EvaluationSettings) -> None:
    catalogue = load_expert_catalogue(settings.catalogue_file)
    report = build_trace_report(
        TraceStore(settings.traces_directory), catalogue, _create_selector(settings)
    )
    settings.reports_directory.mkdir(parents=True, exist_ok=True)
    report_file = settings.reports_directory / "traces.md"
    report_file.write_text(report, encoding="utf-8")
    typer.echo(f"wrote {report_file}")


def _create_selector(settings: EvaluationSettings) -> ExpertSelector:
    return ExpertSelector(
        SelectionRule(settings.selection_rule),
        selection_ratio=settings.selection_ratio,
        selection_gap=settings.selection_gap,
    )

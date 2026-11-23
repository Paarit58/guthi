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
from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule
from guthi.evaluation.baselines import PETALS_70B_REFERENCE, compute_single_model_baseline
from guthi.evaluation.benchmark_loader import BenchmarkLoader, BenchmarkQuestion
from guthi.evaluation.experiment_runner import DEFAULT_SEED_COUNT, ExperimentRunner
from guthi.evaluation.result_plots import load_experiments, plot_experiments
from guthi.evaluation.routing_profile_builder import create_routing_profile, form_teams
from guthi.evaluation.trace_collector import (
    TraceCollector,
    count_missing_answers,
    select_baseline_questions,
)
from guthi.evaluation.trace_report import build_trace_report
from guthi.evaluation.trace_store import TraceStore
from guthi.evaluation.validation_report import build_validation_report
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
def collect_traces(
    config: ConfigOption = DEFAULT_EVALUATION_FILE,
    models: Annotated[
        list[str] | None,
        typer.Option(
            "--models",
            help="Only record these models' answers, then stop (repeatable). For batches.",
        ),
    ] = None,
    is_finish: Annotated[
        bool,
        typer.Option(
            "--finish",
            help="Only the last step: match scores, routing profile, combiner runs, report. "
            "Refuses to run while any planned answer is missing.",
        ),
    ] = False,
) -> None:
    """Record every model on every question (resumable), then the routing profile, the
    combiner runs and the report. Use --models and --finish to do it in batches (D71)."""
    configure_logging("INFO", "evaluate")
    settings = load_evaluation_settings(config)
    if models and is_finish:
        raise typer.BadParameter("use either --models or --finish, not both")
    if models:
        asyncio.run(_collect_answers(settings, models))
        return
    if not is_finish:
        asyncio.run(_collect_answers(settings, None))
    asyncio.run(_finish_traces(settings))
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
    run_ids: Annotated[
        list[str],
        typer.Argument(
            help="Experiment ids under data/experiments, run folders, or sweep folders."
        ),
    ],
    output: Annotated[Path, typer.Option(help="Where the charts go.")] = Path(
        "data/reports/charts"
    ),
    with_baselines: Annotated[
        bool, typer.Option(help="Add B1 (from traces) and B5 (reference values).")
    ] = False,
    config: ConfigOption = DEFAULT_EVALUATION_FILE,
) -> None:
    """Draw the result charts for these experiments, simulations or sweeps."""
    directories = _resolve_run_directories(run_ids)
    missing = [d for d in directories if not (d / "metrics.json").exists()]
    if missing:
        raise typer.BadParameter(f"no metrics.json in: {', '.join(map(str, missing))}")
    references = []
    if with_baselines:
        settings = load_evaluation_settings(config)
        single = compute_single_model_baseline(
            TraceStore(settings.traces_directory), load_expert_catalogue(settings.catalogue_file)
        )
        if single:
            references.append(single)
        accuracies = list(PETALS_70B_REFERENCE["accuracy_by_set"].values())
        references.append(
            {"label": PETALS_70B_REFERENCE["label"], "accuracy": sum(accuracies) / len(accuracies)}
        )
    for path in plot_experiments(load_experiments(directories), output, references):
        typer.echo(str(path))


@evaluate_app.command(name="validate")
def validate_simulator(
    emulation: Annotated[str, typer.Argument(help="Emulation experiment id or folder.")],
    simulation: Annotated[Path, typer.Argument(help="Simulation run folder of the same scenario.")],
    output: Annotated[Path, typer.Option(help="Report file.")] = Path("data/reports/validation.md"),
) -> None:
    """Compare simulation with emulation and write the validation report."""
    report, is_within = build_validation_report(
        _resolve_run_directories([emulation])[0], simulation
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    typer.echo(f"wrote {output}: simulator {'within' if is_within else 'outside'} tolerance")


def _resolve_run_directories(run_ids: list[str]) -> list[Path]:
    """Accept experiment ids, run folders, and sweep folders (expanded from sweep.json)."""
    directories: list[Path] = []
    for run_id in run_ids:
        path = Path(run_id)
        if (path / "sweep.json").exists():
            sweep = json.loads((path / "sweep.json").read_text("utf-8"))
            directories += [Path(directory) for directory in sweep.values()]
        elif path.is_dir():
            directories.append(path)
        else:
            directories.append(DEFAULT_EXPERIMENTS_DIRECTORY / run_id)
    return directories


def _load_or_sample_questions(
    settings: EvaluationSettings, store: TraceStore
) -> list[BenchmarkQuestion]:
    """The saved sample if there is one (so reruns use the same questions), else a new one."""
    questions = store.load_questions()
    if not questions:
        questions = BenchmarkLoader(settings).load_questions()
        store.save_questions(questions)
    return questions


def _plan_answers(
    settings: EvaluationSettings, catalogue: ExpertCatalogue, questions: list[BenchmarkQuestion]
) -> dict[str, list[BenchmarkQuestion]]:
    """Which questions each model must answer: the routed pool all of them, single-model
    baselines only their test subset (D71)."""
    pool = settings.trace_models or [
        v.ollama_model for t in catalogue.list_experts() for v in t.variants
    ]
    plan: dict[str, list[BenchmarkQuestion]] = {m: list(questions) for m in pool}
    baseline_questions = select_baseline_questions(questions, settings.baseline_test_per_set)
    for model in settings.baseline_models:
        plan[model] = baseline_questions
    return plan


async def _collect_answers(settings: EvaluationSettings, models: list[str] | None) -> None:
    """Record answers (resumable): the given models only, or every planned model."""
    catalogue = load_expert_catalogue(settings.catalogue_file)
    store = TraceStore(settings.traces_directory)
    plan = _plan_answers(settings, catalogue, _load_or_sample_questions(settings, store))
    unknown = [m for m in models or [] if m not in plan]
    if unknown:
        raise typer.BadParameter(f"not in the pool or the baselines: {', '.join(unknown)}")
    async with httpx.AsyncClient() as client:
        collector = TraceCollector(
            catalogue,
            OllamaModelServer(client, settings.ollama_url),
            store,
            settings.safety_cap_tokens,
        )
        for model in models or list(plan):
            await collector.collect_expert_traces(plan[model], [model])
    left = count_missing_answers(store, plan)
    typer.echo("all planned answers recorded" if not left else f"answers still missing: {left}")


async def _finish_traces(settings: EvaluationSettings) -> None:
    """Match scores, the routing profile, combiner runs on the routed teams, Parquet files."""
    catalogue = load_expert_catalogue(settings.catalogue_file)
    store = TraceStore(settings.traces_directory)
    questions = _load_or_sample_questions(settings, store)
    missing = count_missing_answers(store, _plan_answers(settings, catalogue, questions))
    if missing:
        raise typer.BadParameter(f"answers still missing, run those batches first: {missing}")
    async with httpx.AsyncClient() as client:
        collector = TraceCollector(
            catalogue,
            OllamaModelServer(client, settings.ollama_url),
            store,
            settings.safety_cap_tokens,
        )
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
        if settings.routing_method == "accuracy":
            # Avengers-style (D69): clusters and per-model accuracy from the calibration traces;
            # the combiner is then recorded on exactly the teams this router forms.
            pool = settings.trace_models or [
                v.ollama_model for t in catalogue.list_experts() for v in t.variants
            ]
            profile = await create_routing_profile(
                store, embedder, _embedder_model_name(settings), pool, settings
            )
            teams = form_teams(profile, store.load_question_clusters(), settings.team_size)
            for split in settings.combiner_splits:
                await collector.collect_combiner_traces_for_teams(
                    [q for q in questions if q.split == split], teams
                )
        else:
            for split in settings.combiner_splits:
                await collector.collect_combiner_traces(
                    [q for q in questions if q.split == split], _create_selector(settings)
                )
    store.export_parquet()


def _embedder_model_name(settings: EvaluationSettings) -> str:
    return "hashing" if settings.embedder_kind == "hashing" else "all-MiniLM-L6-v2"


def _write_report(settings: EvaluationSettings) -> None:
    catalogue = load_expert_catalogue(settings.catalogue_file)
    report = build_trace_report(
        TraceStore(settings.traces_directory),
        catalogue,
        _create_selector(settings),
        settings.team_size,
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

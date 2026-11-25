"""Tests for the SimPy simulator with synthetic traces."""

from pathlib import Path

import pytest
import yaml

from guthi.config.settings_loader import load_scenario_settings

from tests.synthetic_traces import write_synthetic_traces

pytest.importorskip("simpy")

from guthi.simulation.simulation_engine import SimulationEngine, simulate_scenario  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def write_scenario(tmp_path: Path, **changes: object) -> Path:
    traces = write_synthetic_traces(
        tmp_path / "traces", REPOSITORY_ROOT / "catalogue" / "experts.yaml"
    )
    values = {
        "mode": "simulate",
        "seed": 11,
        "duration_s": 600,
        "nodes": [
            {
                "count": 1,
                "region_id": "ktm",
                "hardware": "mac_16",
                "coordinator": True,
                "churn": False,
            },
            {"count": 12, "region_id": "ktm", "hardware": "mac_16"},
            {"count": 8, "region_id": "pkr", "hardware": "gpu_12"},
            {"count": 6, "region_id": "del", "hardware": "cpu_laptop"},
        ],
        "churn": {"mean_online_s": 300, "mean_offline_s": 100},
        "workload": {
            "rate_per_s": 0.5,
            "question_source": "benchmark_test",
            "region_mix": {"ktm": 0.5, "pkr": 0.3, "del": 0.2},
        },
        "placement": {"policy": "gap_filling"},
        "traces_directory": str(traces.directory),
    } | changes
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(values), "utf-8")
    return path


def test_answers_questions_and_reports_honest_combiner_numbers(tmp_path: Path) -> None:
    engine = SimulationEngine(load_scenario_settings(write_scenario(tmp_path)))

    rows = engine.run()
    metrics = engine.summarise()

    answered = [r for r in rows if r["status"] == "answered"]
    assert len(answered) > 150
    assert metrics["accuracy"] > 0.3
    assert {r["method"] for r in answered} & {"combined", "agreed", "direct"}
    assert 0.0 <= metrics["combiner_assumed_share"] <= 1.0
    assert metrics["accuracy_without_assumed"] is not None
    assert metrics["departures_detected"] > 0
    assert metrics["missing_traces"] == 0
    assert all(r["latency_s"] <= 20.5 for r in answered)


def test_same_seed_gives_identical_metrics(tmp_path: Path) -> None:
    scenario = load_scenario_settings(write_scenario(tmp_path))

    first = SimulationEngine(scenario)
    first.run()
    second = SimulationEngine(scenario)
    second.run()

    assert first.summarise() == second.summarise()
    assert first.rows == second.rows


def test_one_expert_routing_never_combines(tmp_path: Path) -> None:
    path = write_scenario(
        tmp_path,
        routing={"min_expert_types": 1, "max_expert_types": 1},
        churn={"mean_online_s": 300, "mean_offline_s": 100, "is_enabled": False},
    )
    engine = SimulationEngine(load_scenario_settings(path))

    rows = engine.run()

    assert {r["method"] for r in rows if r["status"] == "answered"} <= {"direct", "timeout"}


def test_writes_results_and_metrics_per_seed(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    metrics = simulate_scenario(
        write_scenario(tmp_path, duration_s=120), tmp_path / "out", seed_count=2
    )

    assert [m["seed"] for m in metrics["per_seed"]] == [11, 12]
    run_directory = Path(metrics["run_directory"])
    assert (run_directory / "results.parquet").exists()
    assert (run_directory / "metrics.json").exists()


async def test_accuracy_routing_uses_recorded_combiner_results_for_its_teams(
    tmp_path: Path,
) -> None:
    """With combiner traces keyed by the routed teams (D69), outcomes are recorded, not assumed."""
    from guthi.adapters.embedder.hashing_embedder import HashingEmbedder
    from guthi.config.evaluation_settings import EvaluationSettings
    from guthi.domain.models.identifiers import ExpertTypeId
    from guthi.domain.models.trace_record import TraceRecord
    from guthi.evaluation.routing_profile_builder import create_routing_profile, form_teams
    from guthi.evaluation.trace_store import TraceStore

    scenario_file = write_scenario(tmp_path, routing={"method": "accuracy", "team_size": 2})
    scenario = load_scenario_settings(scenario_file)
    store = TraceStore(scenario.traces_directory)
    models = sorted(
        {r.ollama_model for m in store.list_expert_models() for r in store.load_expert_records(m)}
    )
    profile = await create_routing_profile(
        store, HashingEmbedder(), "hashing", models, EvaluationSettings(routing_cluster_count=4)
    )
    for question_id, team in form_teams(
        profile, store.load_question_clusters(), team_size=2
    ).items():
        for combiner_model in ("qwen3:4b-instruct", "qwen2.5:7b"):
            store.append_combiner_record(
                TraceRecord(
                    question_id=question_id,
                    benchmark="b",
                    expert_type_id=ExpertTypeId("combiner"),
                    ollama_model=combiner_model,
                    text="Answer: 1",
                    is_correct=True,
                    prompt_tokens=1,
                    output_tokens=100,
                    compute_s=1.0,
                    combined_ollama_models=team,
                )
            )

    engine = SimulationEngine(scenario)
    engine.run()
    metrics = engine.summarise()

    assert metrics["questions_reached"] > 100
    assert metrics["combiner_assumed_share"] < 0.2  # only when a team member was unreachable


async def test_team_coverage_places_the_most_needed_model_in_every_region(
    tmp_path: Path,
) -> None:
    """Team-coverage placement (D74) runs in the simulator from the same routing profile."""
    from guthi.adapters.embedder.hashing_embedder import HashingEmbedder
    from guthi.config.evaluation_settings import EvaluationSettings
    from guthi.domain.placement.model_need import compute_model_need
    from guthi.evaluation.routing_profile_builder import create_routing_profile
    from guthi.evaluation.trace_store import TraceStore

    scenario_file = write_scenario(
        tmp_path,
        routing={"method": "accuracy", "team_size": 2},
        placement={"policy": "team_coverage"},
        churn={"mean_online_s": 300, "mean_offline_s": 100, "is_enabled": False},
    )
    scenario = load_scenario_settings(scenario_file)
    store = TraceStore(scenario.traces_directory)
    models = sorted(
        {r.ollama_model for m in store.list_expert_models() for r in store.load_expert_records(m)}
    )
    profile = await create_routing_profile(
        store, HashingEmbedder(), "hashing", models, EvaluationSettings(routing_cluster_count=4)
    )
    most_needed = compute_model_need(profile, team_size=2).list_needed_models()[0]

    engine = SimulationEngine(scenario)
    rows = engine.run()

    plan = engine._coordinator.plan
    region_of = {p.node_id: p.region_id for p in engine._coordinator._hosts.values()}
    regions_with_most_needed = {
        region_of[a.node_id]
        for a in plan.assignments
        if a.ollama_model == most_needed and a.expert_type_id != "combiner"
    }
    assert regions_with_most_needed == {"ktm", "pkr"}  # del's CPU laptops are too slow
    assert sum(1 for r in rows if r["status"] == "answered") > 100

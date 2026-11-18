"""Tests for the step 11 sweep, the B1 baseline and the emulation-matching speed option."""

from pathlib import Path

import pytest
import yaml

from guthi.config.settings_loader import load_expert_catalogue, load_scenario_settings
from guthi.evaluation.baselines import PETALS_70B_REFERENCE, compute_single_model_baseline
from guthi.simulation.sweep import build_sweep

from tests.synthetic_traces import write_synthetic_traces

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
BASE = yaml.safe_load((REPOSITORY_ROOT / "configs/scenarios/simulation_500_peers.yaml").read_text())


def test_builds_every_experiment_at_every_size() -> None:
    sweep = build_sweep(BASE, sizes=(50, 200))

    for size in (50, 200):
        for share in (0, 10, 20, 40):
            assert f"e4_n{size}_churn{share}" in sweep
        assert f"b3_n{size}_random" in sweep
        assert f"b2_n{size}_one_expert" in sweep
        assert f"e6_n{size}_large_variants_only" in sweep
        assert f"e3_n{size}_deadline10_delay_x3" in sweep
    assert sweep["b4_centralised_team"]["network"]["delay_multiplier"] == 0


def test_scales_node_counts_and_keeps_one_coordinator() -> None:
    sweep = build_sweep(BASE, sizes=(50,))
    nodes = sweep["e4_n50_churn20"]["nodes"]

    assert sum(1 for g in nodes if g.get("coordinator")) == 1
    assert sum(g["count"] for g in nodes) == 50
    assert sweep["e4_n50_churn0"]["churn"]["is_enabled"] is False
    churn = sweep["e4_n50_churn40"]["churn"]
    assert churn["mean_offline_s"] / (
        churn["mean_online_s"] + churn["mean_offline_s"]
    ) == pytest.approx(0.4)


def test_every_sweep_scenario_is_valid(tmp_path: Path) -> None:
    for name, values in build_sweep(BASE, sizes=(50,)).items():
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(values), "utf-8")
        assert load_scenario_settings(path).mode == "simulate"


def test_single_model_baseline_picks_the_best_general_variant(tmp_path: Path) -> None:
    catalogue_file = REPOSITORY_ROOT / "catalogue" / "experts.yaml"
    store = write_synthetic_traces(tmp_path, catalogue_file)

    baseline = compute_single_model_baseline(store, load_expert_catalogue(catalogue_file))

    assert baseline["label"].startswith("B1")
    assert 0 <= baseline["accuracy"] <= 1
    assert set(baseline["accuracy_by_set"]) == {"gsm8k", "general", "medical"}
    assert "reference" in PETALS_70B_REFERENCE["label"]


def test_fastest_class_speed_matches_emulation(tmp_path: Path) -> None:
    pytest.importorskip("simpy")
    from guthi.simulation.simulation_engine import SimulationEngine

    store = write_synthetic_traces(
        tmp_path / "traces", REPOSITORY_ROOT / "catalogue" / "experts.yaml"
    )
    values = {
        "mode": "simulate",
        "seed": 1,
        "duration_s": 60,
        "nodes": [
            {
                "count": 1,
                "region_id": "ktm",
                "hardware": "mac_16",
                "coordinator": True,
                "churn": False,
            },
            {"count": 2, "region_id": "ktm", "hardware": "gpu_24"},
        ],
        "churn": {"mean_online_s": 100, "mean_offline_s": 10, "is_enabled": False},
        "workload": {
            "rate_per_s": 0.1,
            "question_source": "benchmark_test",
            "region_mix": {"ktm": 1.0},
        },
        "traces_directory": str(store.directory),
        "speed_reference": "fastest_class",
    }
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(values), "utf-8")

    engine = SimulationEngine(load_scenario_settings(path))

    factors = sorted(peer.speed_factor for peer in engine._peers.values())
    assert factors == pytest.approx([1.0, 1.0, 2.5])  # gpu_24 runs at reference speed

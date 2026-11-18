"""A tiny sweep end to end: scenarios, simulations, and every comparison chart."""

from pathlib import Path

import pytest
import yaml

from guthi.evaluation.result_plots import load_experiments, plot_experiments

from tests.synthetic_traces import write_synthetic_traces

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def test_runs_a_small_sweep_and_draws_its_charts(tmp_path: Path) -> None:
    pytest.importorskip("simpy")
    pytest.importorskip("matplotlib")
    from guthi.simulation.sweep import run_sweep

    store = write_synthetic_traces(
        tmp_path / "traces", REPOSITORY_ROOT / "catalogue" / "experts.yaml"
    )
    base = yaml.safe_load(
        (REPOSITORY_ROOT / "configs/scenarios/simulation_500_peers.yaml").read_text()
    )
    base |= {"duration_s": 120, "traces_directory": str(store.directory)}
    base_file = tmp_path / "base.yaml"
    base_file.write_text(yaml.safe_dump(base), "utf-8")

    folder = run_sweep(base_file, tmp_path / "sweep", seed_count=1, sizes=(20, 40))

    import json

    runs = json.loads((folder / "sweep.json").read_text())
    assert len(runs) == 2 * 13 + 1  # per size: 4 churn, random, B2, E6, 6 deadline x delay; plus B4
    written = plot_experiments(
        load_experiments([Path(d) for d in runs.values()]),
        tmp_path / "charts",
        references=[{"label": "B5 (reference)", "accuracy": 0.6}],
    )
    names = {path.name for path in written}
    assert {
        "churn_vs_accuracy.png",
        "deadline_vs_accuracy.png",
        "accuracy_vs_size.png",
        "guthi_vs_baselines.png",
    } <= names

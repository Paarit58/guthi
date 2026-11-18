"""Tests for the result charts with synthetic experiment folders."""

import json
from pathlib import Path

import pytest

from guthi.evaluation.result_plots import load_experiments, plot_experiments


def write_experiment(root: Path, label: str, accuracy: float, **facts: object) -> Path:
    pd = pytest.importorskip("pandas")
    directory = root / label
    directory.mkdir()
    metrics = {
        "label": label,
        "facts": {
            "deadline_s": 20,
            "delay_multiplier": 1,
            "offline_share": 0.0,
            "is_single_model": False,
        }
        | facts,
        "summary": {
            "accuracy": {"mean": accuracy, "std": 0.02},
            "latency_median_s": {"mean": 8.0, "std": 0.5},
        },
    }
    (directory / "metrics.json").write_text(json.dumps(metrics), "utf-8")
    pd.DataFrame({"status": ["answered"] * 3, "latency_s": [5.0, 8.0, 11.0]}).to_parquet(
        directory / "results.parquet"
    )
    return directory


def test_draws_every_supported_chart(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    directories = [
        write_experiment(tmp_path, "b1_single", 0.45, is_single_model=True),
        write_experiment(tmp_path, "d10", 0.55, deadline_s=10),
        write_experiment(tmp_path, "d20", 0.62, deadline_s=20),
        write_experiment(tmp_path, "d20x3", 0.58, deadline_s=20, delay_multiplier=3),
        write_experiment(tmp_path, "d30x3", 0.61, deadline_s=30, delay_multiplier=3),
        write_experiment(tmp_path, "churn20", 0.5, offline_share=0.2),
    ]

    written = plot_experiments(load_experiments(directories), tmp_path / "charts")

    names = {path.name for path in written}
    assert names == {
        "accuracy_vs_latency.png",
        "latency_distribution.png",
        "deadline_vs_accuracy.png",
        "churn_vs_accuracy.png",
        "swarm_vs_single.png",
        "guthi_vs_baselines.png",
    }
    assert all(path.stat().st_size > 1000 for path in written)


def test_skips_comparisons_the_experiments_cannot_show(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    directory = write_experiment(tmp_path, "only", 0.6)

    written = plot_experiments(load_experiments([directory]), tmp_path / "charts")

    assert {path.name for path in written} == {
        "accuracy_vs_latency.png",
        "latency_distribution.png",
    }


def test_compares_placement_at_scale_and_reference_baselines(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    directories = [
        write_experiment(
            tmp_path,
            f"e5_n{n}_{policy}",
            accuracy,
            node_count=n,
            offline_share=0.2,
            placement_policy=policy,
        )
        for n, policy, accuracy in [
            (50, "gap_filling", 0.6),
            (500, "gap_filling", 0.65),
            (50, "random", 0.5),
            (500, "random", 0.52),
        ]
    ]

    written = plot_experiments(
        load_experiments(directories),
        tmp_path / "charts",
        references=[{"label": "B5 (reference)", "accuracy": 0.6}],
    )

    names = {path.name for path in written}
    assert "accuracy_vs_size.png" in names
    assert "guthi_vs_baselines.png" in names

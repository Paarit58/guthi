"""Tests for the simulator-vs-emulation validation report."""

import json
from pathlib import Path

import pytest
import yaml

from guthi.evaluation.validation_report import build_validation_report, compute_ks_distance


def test_ks_distance_is_zero_for_equal_and_one_for_disjoint_samples() -> None:
    assert compute_ks_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert compute_ks_distance([1.0, 2.0], [5.0, 6.0]) == 1.0


def write_results(
    directory: Path, latencies: list[float], correct: list[bool], seeds: list[int]
) -> None:
    pd = pytest.importorskip("pandas")
    directory.mkdir(parents=True)
    pd.DataFrame(
        {
            "seed": seeds,
            "status": ["answered"] * len(latencies),
            "method": ["agreed"] * len(latencies),
            "latency_s": latencies,
            "is_correct": correct,
        }
    ).to_parquet(directory / "results.parquet")


def write_emulation(directory: Path, overrun_by_seed: dict[int, float], **results: list) -> None:  # type: ignore[type-arg]
    write_results(directory, **results)
    for seed, share in overrun_by_seed.items():
        run = directory / "runs" / f"run-{seed}"
        run.mkdir(parents=True)
        (run / "scenario.yaml").write_text(yaml.safe_dump({"seed": seed}), "utf-8")
        (run / "summary.json").write_text(json.dumps({"overrun_share": share}), "utf-8")


def test_passes_when_simulation_matches_and_skips_overrun_seeds(tmp_path: Path) -> None:
    latencies = [4.0 + 0.1 * i for i in range(40)]
    write_emulation(
        tmp_path / "emulation",
        {1: 0.01, 2: 0.2},
        latencies=latencies + [30.0] * 40,
        correct=[True] * 30 + [False] * 10 + [False] * 40,
        seeds=[1] * 40 + [2] * 40,
    )
    write_results(tmp_path / "simulation", latencies, [True] * 29 + [False] * 11, [7] * 40)

    report, is_within = build_validation_report(tmp_path / "emulation", tmp_path / "simulation")

    assert is_within
    assert "seed 2: 20.0%" in report
    assert "Seeds used: [1]" in report


def test_fails_when_latency_differs(tmp_path: Path) -> None:
    write_emulation(
        tmp_path / "emulation", {1: 0.0}, latencies=[5.0] * 20, correct=[True] * 20, seeds=[1] * 20
    )
    write_results(tmp_path / "simulation", [9.0] * 20, [True] * 20, [1] * 20)

    _, is_within = build_validation_report(tmp_path / "emulation", tmp_path / "simulation")

    assert not is_within

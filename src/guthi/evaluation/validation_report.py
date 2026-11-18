"""Step 11 validation: does the simulator match the emulated system on the same scenario?

Compares an emulation experiment (data/experiments/<id>) with a simulation run of the same
scenario (data/simulations/<id>) and writes data/reports/validation.md. Only emulation seeds
whose overrun share is under 5% are used (the shared-Ollama limitation).

Tolerance (decisions D54): the simulator matches when accuracy differs by at most 5 points,
the median latency by at most 20%, the 95th-percentile latency by at most 25%, and the
latency distributions by a Kolmogorov-Smirnov distance of at most 0.2.
"""

import json
from bisect import bisect_right
from pathlib import Path
from typing import Any

import yaml

MAX_ACCURACY_DIFFERENCE = 0.05
MAX_MEDIAN_LATENCY_RATIO = 0.20
MAX_P95_LATENCY_RATIO = 0.25
MAX_KS_DISTANCE = 0.2
MAX_OVERRUN_SHARE = 0.05


def compute_ks_distance(first: list[float], second: list[float]) -> float:
    """Largest gap between the two empirical distribution functions."""
    if not first or not second:
        return 1.0
    first_sorted, second_sorted = sorted(first), sorted(second)
    distance = 0.0
    for value in first_sorted + second_sorted:
        first_cdf = bisect_right(first_sorted, value) / len(first_sorted)
        second_cdf = bisect_right(second_sorted, value) / len(second_sorted)
        distance = max(distance, abs(first_cdf - second_cdf))
    return distance


def list_accepted_seeds(experiment_directory: Path) -> tuple[set[int], dict[int, float]]:
    """Seeds of emulation runs with overruns under 5%, and every run's overrun share."""
    shares: dict[int, float] = {}
    for summary_file in sorted((experiment_directory / "runs").glob("*/summary.json")):
        scenario = yaml.safe_load((summary_file.parent / "scenario.yaml").read_text("utf-8"))
        summary = json.loads(summary_file.read_text("utf-8"))
        shares[int(scenario["seed"])] = float(summary.get("overrun_share", 0.0))
    return {seed for seed, share in shares.items() if share < MAX_OVERRUN_SHARE}, shares


def build_validation_report(
    emulation_directory: Path, simulation_directory: Path
) -> tuple[str, bool]:
    """Return the report as Markdown and whether the simulator is within tolerance."""
    import pandas as pd

    accepted, overrun_shares = list_accepted_seeds(emulation_directory)
    emulation = pd.read_parquet(emulation_directory / "results.parquet")
    emulation = emulation[emulation["seed"].isin(accepted)]
    simulation = pd.read_parquet(simulation_directory / "results.parquet")
    sides = {"emulation": _describe(emulation), "simulation": _describe(simulation)}
    emulated, simulated = sides["emulation"], sides["simulation"]
    checks = [
        (
            "Accuracy difference",
            abs(emulated["accuracy"] - simulated["accuracy"]),
            MAX_ACCURACY_DIFFERENCE,
            "{:.1%}",
        ),
        (
            "Median latency difference (relative)",
            _relative(emulated["latency_median_s"], simulated["latency_median_s"]),
            MAX_MEDIAN_LATENCY_RATIO,
            "{:.1%}",
        ),
        (
            "95th-percentile latency difference (relative)",
            _relative(emulated["latency_p95_s"], simulated["latency_p95_s"]),
            MAX_P95_LATENCY_RATIO,
            "{:.1%}",
        ),
        (
            "Latency distributions (Kolmogorov-Smirnov distance)",
            compute_ks_distance(emulated["latencies"], simulated["latencies"]),
            MAX_KS_DISTANCE,
            "{:.3f}",
        ),
    ]
    is_within = bool(accepted) and all(value <= limit for _, value, limit, _ in checks)
    lines = [
        "# Validation: simulator vs emulation",
        "",
        f"- Emulation: `{emulation_directory}`; simulation: `{simulation_directory}`.",
        "- Overrun share per emulation seed (runs at 5% or more are excluded): "
        + ", ".join(f"seed {s}: {v:.1%}" for s, v in sorted(overrun_shares.items())),
        f"- Seeds used: {sorted(accepted) or 'none'}",
        "",
        "| | Emulation | Simulation |",
        "| --- | --- | --- |",
        f"| Questions | {emulated['questions']} | {simulated['questions']} |",
        f"| Accuracy | {emulated['accuracy']:.1%} | {simulated['accuracy']:.1%} |",
        _format_row("Median latency", emulated["latency_median_s"], simulated["latency_median_s"]),
        _format_row(
            "95th-percentile latency", emulated["latency_p95_s"], simulated["latency_p95_s"]
        ),
        f"| Methods | {emulated['methods']} | {simulated['methods']} |",
        "",
        "| Check | Value | Tolerance | Within |",
        "| --- | --- | --- | --- |",
    ]
    for name, value, limit, number_format in checks:
        lines.append(
            f"| {name} | {number_format.format(value)} | {number_format.format(limit)} | "
            f"{'yes' if value <= limit else 'no'} |"
        )
    lines += ["", f"**Result:** the simulator is {'within' if is_within else 'outside'} tolerance."]
    return "\n".join(lines) + "\n", is_within


def _describe(frame: Any) -> dict[str, Any]:
    reached = frame[frame["status"] != "skipped"]
    answered = reached[reached["status"] == "answered"]
    latencies = sorted(float(v) for v in answered["latency_s"].dropna())
    return {
        "questions": len(reached),
        "accuracy": float(reached["is_correct"].fillna(False).astype(bool).mean())
        if len(reached)
        else 0.0,
        "latency_median_s": _percentile(latencies, 0.5),
        "latency_p95_s": _percentile(latencies, 0.95),
        "latencies": latencies,
        "methods": {
            k: round(v, 3) for k, v in answered["method"].value_counts(normalize=True).items()
        },
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    return values[min(len(values) - 1, round(fraction * (len(values) - 1)))]


def _relative(first: float, second: float) -> float:
    return abs(first - second) / first if first else 1.0


def _format_row(name: str, emulated_s: float, simulated_s: float) -> str:
    return f"| {name} | {emulated_s:.2f} s | {simulated_s:.2f} s |"

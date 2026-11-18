"""Step 11 sweeps: E3 to E6 and baselines B2 to B4 as simulation scenarios, at several sizes.

From one base scenario this writes one scenario per configuration (node counts scaled to the
size, the coordinator kept), runs each with the simulator, and lists them in sweep.json so
`guthi evaluate plot` can draw the comparisons.
"""

import json
from pathlib import Path
from typing import Any

import yaml

from guthi.simulation.simulation_engine import simulate_scenario

SIZES = (50, 200, 500)
CHURN_OFFLINE_SHARES = (0.0, 0.1, 0.2, 0.4)
MEAN_ONLINE_S = 1200.0


def build_sweep(base: dict[str, Any], sizes: tuple[int, ...] = SIZES) -> dict[str, dict[str, Any]]:
    """name -> scenario values for every configuration of the sweep."""
    scenarios: dict[str, dict[str, Any]] = {}
    for size in sizes:
        sized = _scale_nodes(base, size)
        for share in CHURN_OFFLINE_SHARES:  # E4: churn; also E5's gap-filling arm at 20%
            scenarios[f"e4_n{size}_churn{round(share * 100)}"] = _with_churn(sized, share)
        churned = _with_churn(sized, 0.2)
        # B3 (random placement), which is also E5's random arm.
        scenarios[f"b3_n{size}_random"] = churned | {
            "placement": {**sized.get("placement", {}), "policy": "random"}
        }
        scenarios[f"b2_n{size}_one_expert"] = churned | {
            "routing": {**sized.get("routing", {}), "min_expert_types": 1, "max_expert_types": 1}
        }
        scenarios[f"e6_n{size}_large_variants_only"] = churned | {
            "catalogue_file": "catalogue/experts_large_only.yaml"
        }
        for deadline in (10, 20, 30):  # E3: deadline x delay, no churn
            for multiplier in (1, 3):
                scenarios[f"e3_n{size}_deadline{deadline}_delay_x{multiplier}"] = _with_churn(
                    sized, 0.0
                ) | {
                    "routing": {
                        **sized.get("routing", {}),
                        "deadline_s": deadline,
                        "combiner_reserve_s": round(deadline * 0.3, 1),
                    },
                    "network": {**sized.get("network", {}), "delay_multiplier": multiplier},
                }
    largest = _scale_nodes(base, max(sizes))
    scenarios["b4_centralised_team"] = _with_churn(largest, 0.0) | {  # one place, no network
        "network": {**largest.get("network", {}), "delay_multiplier": 0}
    }
    return scenarios


def run_sweep(
    base_file: Path, output_directory: Path, seed_count: int, sizes: tuple[int, ...] = SIZES
) -> Path:
    """Write and simulate every scenario; return the sweep folder (with sweep.json)."""
    base = yaml.safe_load(base_file.read_text("utf-8"))
    scenarios_directory = output_directory / "scenarios"
    scenarios_directory.mkdir(parents=True, exist_ok=True)
    runs: dict[str, str] = {}
    for name, values in build_sweep(base, sizes).items():
        scenario_file = scenarios_directory / f"{name}.yaml"
        scenario_file.write_text(yaml.safe_dump(values, sort_keys=False), "utf-8")
        metrics = simulate_scenario(scenario_file, output_directory / "runs", seed_count)
        runs[name] = metrics["run_directory"]
    (output_directory / "sweep.json").write_text(json.dumps(runs, indent=2), "utf-8")
    return output_directory


def _scale_nodes(base: dict[str, Any], size: int) -> dict[str, Any]:
    groups = base["nodes"]
    coordinator = [g for g in groups if g.get("coordinator")]
    others = [g for g in groups if not g.get("coordinator")]
    total = sum(g["count"] for g in others)
    remaining = size - sum(g["count"] for g in coordinator)
    scaled = [g | {"count": max(1, round(g["count"] * remaining / total))} for g in others]
    largest = max(range(len(scaled)), key=lambda i: scaled[i]["count"])
    scaled[largest]["count"] += remaining - sum(g["count"] for g in scaled)  # exact size
    return base | {"nodes": coordinator + scaled}


def _with_churn(values: dict[str, Any], offline_share: float) -> dict[str, Any]:
    if offline_share <= 0:
        return values | {
            "churn": {"mean_online_s": MEAN_ONLINE_S, "mean_offline_s": 300.0, "is_enabled": False}
        }
    offline_s = MEAN_ONLINE_S * offline_share / (1 - offline_share)
    return values | {
        "churn": {"mean_online_s": MEAN_ONLINE_S, "mean_offline_s": round(offline_s, 1)}
    }

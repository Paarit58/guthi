"""Result charts (PNG) from experiment folders: accuracy vs latency, latency distribution,
deadline vs accuracy, churn vs accuracy, and the swarm vs one small model.

Style: one validated light palette (blue first, orange second, in that fixed order), thin
2 px lines, 8 pt markers, a recessive grid, text in ink colours (never the series colour),
a legend only when there are two or more series, and one y-axis per chart.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1 to 4, fixed order


def load_experiments(experiment_directories: list[Path]) -> list[dict[str, Any]]:
    """Read metrics.json and the answered latencies of every experiment folder."""
    import pandas as pd

    experiments = []
    for directory in experiment_directories:
        metrics = json.loads((directory / "metrics.json").read_text("utf-8"))
        results_file = directory / "results.parquet"
        latencies: list[float] = []
        if results_file.exists():
            frame = pd.read_parquet(results_file)
            latencies = [
                float(v) for v in frame.loc[frame["status"] == "answered", "latency_s"].dropna()
            ]
        experiments.append(metrics | {"latencies_s": latencies})
    return experiments


DEFAULT_CATALOGUE = "catalogue/experts.yaml"
MAX_LABELLED_CONFIGURATIONS = 12  # more than this cannot be labelled readably in one chart
# The standard swarm: only the factor a chart varies may differ from these.
STANDARD = {
    "placement_policy": "gap_filling",
    "min_expert_types": 2,
    "catalogue_file": DEFAULT_CATALOGUE,
}


def plot_experiments(
    experiments: list[dict[str, Any]],
    output_directory: Path,
    references: list[dict[str, Any]] | None = None,
) -> list[Path]:
    """Draw every chart the given experiments support; return the files written.

    references are baselines that are not runs (B1 from traces, B5 reference values):
    dicts with a label and an accuracy.
    """
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    output_directory.mkdir(parents=True, exist_ok=True)
    charts = [
        _plot_accuracy_vs_latency,
        _plot_latency_distribution,
        _plot_deadline_vs_accuracy,
        _plot_churn_vs_accuracy,
        _plot_swarm_vs_single,
    ]
    written = []
    for chart in charts:
        path = chart(experiments, output_directory)
        if path is not None:
            written.append(path)
    for extra in (
        _plot_accuracy_vs_size(experiments, output_directory),
        _plot_baselines(experiments, references or [], output_directory),
    ):
        if extra is not None:
            written.append(extra)
    return written


def _matches(experiment: dict[str, Any], conditions: dict[str, Any]) -> bool:
    """Whether every condition holds; facts missing from older runs count as standard."""
    facts = experiment["facts"]
    return all(facts.get(key, STANDARD.get(key)) == value for key, value in conditions.items())


def _mean(experiment: dict[str, Any], key: str) -> float | None:
    value = experiment.get("summary", {}).get(key, {}).get("mean")
    return float(value) if value is not None else None


def _std(experiment: dict[str, Any], key: str) -> float:
    return float(experiment.get("summary", {}).get(key, {}).get("std", 0.0))


def _new_axes(title: str, x_label: str, y_label: str):  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    figure.patch.set_facecolor(SURFACE)
    axes.set_facecolor(SURFACE)
    axes.set_title(title, color=TEXT_PRIMARY, loc="left", fontsize=12)
    axes.set_xlabel(x_label, color=TEXT_SECONDARY)
    axes.set_ylabel(y_label, color=TEXT_SECONDARY)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    axes.grid(True, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID)
    return figure, axes


def _save(figure, path: Path) -> Path:  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)
    return path


def _plot_accuracy_vs_latency(experiments: list[dict[str, Any]], output: Path) -> Path | None:
    points = [
        (e, _mean(e, "latency_median_s"), _mean(e, "accuracy"))
        for e in experiments
        if _mean(e, "latency_median_s") is not None and _mean(e, "accuracy") is not None
    ]
    if not points or len(points) > MAX_LABELLED_CONFIGURATIONS:
        return None  # a sweep: the per-factor charts show it readably
    figure, axes = _new_axes(
        "Accuracy vs latency per configuration", "Median latency (s)", "Accuracy"
    )
    key_lines = []
    for number, (experiment, latency_s, accuracy) in enumerate(points, start=1):
        axes.errorbar(
            latency_s,
            accuracy,
            yerr=_std(experiment, "accuracy"),
            fmt="o",
            color=SERIES[0],
            markersize=8,
            elinewidth=2,
            capsize=3,
        )
        # Short numbers next to the points, names in a key: long names would collide.
        axes.annotate(
            str(number),
            (latency_s, accuracy),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
            color=TEXT_PRIMARY,
        )
        key_lines.append(f"{number}  {experiment['label']}")
    axes.text(
        1.02,
        1.0,
        "\n".join(key_lines),
        transform=axes.transAxes,
        fontsize=7.5,
        color=TEXT_SECONDARY,
        va="top",
        ha="left",
        linespacing=1.5,
    )
    figure.set_size_inches(9.0, 4.2)
    axes.set_ylim(0, 1)
    return _save(figure, output / "accuracy_vs_latency.png")


def _plot_latency_distribution(experiments: list[dict[str, Any]], output: Path) -> Path | None:
    with_data = [e for e in experiments if e["latencies_s"]]
    if not with_data or len(with_data) > MAX_LABELLED_CONFIGURATIONS:
        return None
    figure, axes = _new_axes("Latency distribution", "Latency (s)", "")
    boxes = axes.boxplot(
        [e["latencies_s"] for e in with_data],
        orientation="horizontal",
        patch_artist=True,
        widths=0.5,
        medianprops={"color": TEXT_PRIMARY, "linewidth": 2},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": SERIES[0], "alpha": 0.4},
    )
    for box in boxes["boxes"]:
        box.set(facecolor=SERIES[0], alpha=0.35, edgecolor=SERIES[0], linewidth=1.5)
    axes.set_yticks(range(1, len(with_data) + 1), [e["label"] for e in with_data])
    return _save(figure, output / "latency_distribution.png")


def _plot_series(
    experiments: list[dict[str, Any]],
    fact: str,
    group_fact: str | None,
    title: str,
    x_label: str,
    path: Path,
    x_scale: float = 1.0,
    only_where: dict[str, Any] | None = None,
) -> Path | None:
    """Accuracy against one scenario fact, one line per value of group_fact; only
    experiments whose facts match only_where (the other factors held fixed)."""
    swarm = [
        e
        for e in experiments
        if not e["facts"].get("is_single_model") and _matches(e, STANDARD | (only_where or {}))
    ]
    sizes = {e["facts"].get("node_count") for e in swarm}
    if group_fact != "node_count" and len(sizes) > 1:  # one size per line chart: the largest
        largest = max(s for s in sizes if s is not None)
        swarm = [e for e in swarm if e["facts"].get("node_count") == largest]
    groups: dict[Any, list[tuple[float, float, float]]] = defaultdict(list)
    for e in swarm:
        accuracy = _mean(e, "accuracy")
        if accuracy is None:
            continue
        key = e["facts"].get(group_fact) if group_fact else None
        groups[key].append((float(e["facts"][fact]) * x_scale, accuracy, _std(e, "accuracy")))
    if not any(len({x for x, _, _ in points}) >= 2 for points in groups.values()):
        return None
    figure, axes = _new_axes(title, x_label, "Accuracy")
    end_labels: list[tuple[float, float, str]] = []
    for index, (key, points) in enumerate(sorted(groups.items(), key=lambda item: str(item[0]))):
        points.sort()
        xs, ys, errors = zip(*points, strict=True)
        label = _format_group(group_fact, key)
        axes.errorbar(
            xs,
            ys,
            yerr=errors,
            color=SERIES[index % len(SERIES)],
            linewidth=2,
            marker="o",
            markersize=8,
            capsize=3,
            label=label,
        )
        if label:
            end_labels.append((xs[-1], ys[-1], label))
    for x, y, label in _spread_labels(end_labels, min_gap=0.045):
        axes.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(10, 0),
            fontsize=8,
            color=TEXT_SECONDARY,
            va="center",
        )
    if len(groups) >= 2:
        axes.legend(frameon=False, labelcolor=TEXT_SECONDARY, fontsize=9)
    axes.set_ylim(0, 1)
    return _save(figure, path)


def _format_group(group_fact: str | None, key: Any) -> str | None:
    if group_fact == "delay_multiplier":
        return f"delay ×{key:g}"
    if group_fact == "node_count":
        return f"{key} peers"
    if group_fact == "placement_policy":
        return str(key).replace("_", " ")
    return None


def _spread_labels(
    labels: list[tuple[float, float, str]], min_gap: float
) -> list[tuple[float, float, str]]:
    """Move end-of-line labels apart vertically so they never overlap."""
    placed: list[tuple[float, float, str]] = []
    for x, y, label in sorted(labels, key=lambda item: item[1]):
        if placed and y - placed[-1][1] < min_gap:
            y = placed[-1][1] + min_gap
        placed.append((x, y, label))
    return placed


def _plot_deadline_vs_accuracy(experiments: list[dict[str, Any]], output: Path) -> Path | None:
    return _plot_series(
        experiments,
        "deadline_s",
        "delay_multiplier",
        "Deadline vs accuracy",
        "Deadline (s)",
        output / "deadline_vs_accuracy.png",
        only_where={"offline_share": 0.0},
    )


def _plot_churn_vs_accuracy(experiments: list[dict[str, Any]], output: Path) -> Path | None:
    return _plot_series(
        experiments,
        "offline_share",
        "node_count",
        "Churn vs accuracy",
        "Nodes offline (%)",
        output / "churn_vs_accuracy.png",
        x_scale=100,
        only_where={"deadline_s": 20, "delay_multiplier": 1},
    )


def _plot_swarm_vs_single(experiments: list[dict[str, Any]], output: Path) -> Path | None:
    rows = [(e, _mean(e, "accuracy")) for e in experiments if _mean(e, "accuracy") is not None]
    kinds = {bool(e["facts"].get("is_single_model")) for e, _ in rows}
    if kinds != {True, False}:
        return None
    rows.sort(key=lambda row: row[1] or 0.0)
    figure, axes = _new_axes("Swarm vs one small model", "Accuracy", "")
    for index, (experiment, accuracy) in enumerate(rows):
        is_single = bool(experiment["facts"].get("is_single_model"))
        axes.barh(
            index,
            accuracy,
            height=0.6,
            xerr=_std(experiment, "accuracy"),
            color=SERIES[1] if is_single else SERIES[0],
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1.5, "capsize": 3},
            label="one small model" if is_single else "swarm",
        )
        axes.annotate(
            f"{accuracy:.0%}",
            ((accuracy or 0.0) + _std(experiment, "accuracy"), index),  # past the error bar
            textcoords="offset points",
            xytext=(8, 0),
            fontsize=8,
            color=TEXT_PRIMARY,
            va="center",
        )
    axes.set_yticks(range(len(rows)), [e["label"] for e, _ in rows])
    handles, labels = axes.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    axes.legend(
        unique.values(), unique.keys(), frameon=False, labelcolor=TEXT_SECONDARY, fontsize=9
    )
    axes.set_xlim(0, 1)
    return _save(figure, output / "swarm_vs_single.png")


def _plot_accuracy_vs_size(experiments: list[dict[str, Any]], output: Path) -> Path | None:
    """E5: accuracy against swarm size, one line per placement policy (20% churn)."""
    chosen = [
        e
        for e in experiments
        if _matches(
            e,
            {
                "min_expert_types": 2,
                "catalogue_file": DEFAULT_CATALOGUE,
                "deadline_s": 20,
                "delay_multiplier": 1,
            },
        )
        and abs(float(e["facts"].get("offline_share", 0)) - 0.2) < 0.01
    ]
    groups: dict[Any, list[tuple[float, float, float]]] = defaultdict(list)
    for e in chosen:
        accuracy = _mean(e, "accuracy")
        if accuracy is not None and e["facts"].get("node_count"):
            groups[e["facts"]["placement_policy"]].append(
                (float(e["facts"]["node_count"]), accuracy, _std(e, "accuracy"))
            )
    if not any(len(points) >= 2 for points in groups.values()):
        return None
    figure, axes = _new_axes("Placement at scale (20% churn)", "Peers", "Accuracy")
    end_labels = []
    for index, (policy, points) in enumerate(sorted(groups.items())):
        points.sort()
        xs, ys, errors = zip(*points, strict=True)
        label = _format_group("placement_policy", policy)
        axes.errorbar(
            xs,
            ys,
            yerr=errors,
            color=SERIES[index % len(SERIES)],
            linewidth=2,
            marker="o",
            markersize=8,
            capsize=3,
            label=label,
        )
        end_labels.append((xs[-1], ys[-1], label or ""))
    for x, y, label in _spread_labels(end_labels, min_gap=0.045):
        axes.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(10, 0),
            fontsize=8,
            color=TEXT_SECONDARY,
            va="center",
        )
    if len(groups) >= 2:
        axes.legend(frameon=False, labelcolor=TEXT_SECONDARY, fontsize=9)
    axes.set_ylim(0, 1)
    return _save(figure, output / "accuracy_vs_size.png")


def _plot_baselines(
    experiments: list[dict[str, Any]], references: list[dict[str, Any]], output: Path
) -> Path | None:
    """Guthi against each baseline: runs labelled b1 to b4 and the reference values."""
    baselines = [
        e for e in experiments if str(e["label"]).lower().startswith(("b1", "b2", "b3", "b4"))
    ]
    guthi = [
        e
        for e in experiments
        if not str(e["label"]).lower().startswith(("b1", "b2", "b3", "b4"))
        and _matches(e, STANDARD)
        and _mean(e, "accuracy") is not None
    ]
    if not guthi or not (baselines or references):
        return None
    best_guthi = max(
        guthi,
        key=lambda e: (e["facts"].get("node_count") or 0, -(e["facts"].get("offline_share") or 0)),
    )
    bars: list[tuple[str, float, float, str]] = [
        (
            f"Guthi ({best_guthi['label']})",
            _mean(best_guthi, "accuracy") or 0.0,
            _std(best_guthi, "accuracy"),
            "guthi",
        )
    ]
    bars += [
        (str(e["label"]), _mean(e, "accuracy") or 0.0, _std(e, "accuracy"), "baseline")
        for e in baselines
        if _mean(e, "accuracy") is not None
    ]
    bars += [
        (str(r["label"]), float(r["accuracy"]), 0.0, "reference")
        for r in references
        if r.get("accuracy") is not None
    ]
    figure, axes = _new_axes("Guthi vs baselines", "Accuracy", "")
    colours = {"guthi": SERIES[0], "baseline": SERIES[1], "reference": TEXT_SECONDARY}
    names = {"guthi": "Guthi", "baseline": "baseline run", "reference": "reference value (not run)"}
    for index, (_label, accuracy, spread, kind) in enumerate(reversed(bars)):
        axes.barh(
            index,
            accuracy,
            height=0.6,
            xerr=spread or None,
            color=colours[kind],
            hatch="//" if kind == "reference" else None,
            edgecolor=SURFACE,
            label=names[kind],
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1.5, "capsize": 3},
        )
        axes.annotate(
            f"{accuracy:.0%}",
            (accuracy + spread, index),
            textcoords="offset points",
            xytext=(8, 0),
            fontsize=8,
            color=TEXT_PRIMARY,
            va="center",
        )
    axes.set_yticks(range(len(bars)), [label for label, _, _, _ in reversed(bars)])
    handles, labels = axes.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    axes.legend(
        unique.values(),
        unique.keys(),
        frameon=False,
        labelcolor=TEXT_SECONDARY,
        fontsize=8,
        loc="lower right",
    )
    axes.set_xlim(0, 1.1)
    figure.set_size_inches(8.0, max(3.0, 0.55 * len(bars) + 1.2))
    return _save(figure, output / "guthi_vs_baselines.png")

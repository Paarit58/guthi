"""Merge the nodes' JSON logs of one run and summarise answers, repairs and overruns."""

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from guthi.emulation.hardware_emulator import OVERRUN_EVENT, PADDED_EVENT
from guthi.observability import event_names

MAX_OVERRUN_SHARE = 0.05  # runs above this are flagged and not used to validate the simulator


def merge_node_logs(log_files: dict[str, Path], merged_file: Path) -> list[dict[str, Any]]:
    """Read every node's JSON lines, tag them with the node name, sort by time, save."""
    events: list[dict[str, Any]] = []
    for node_name, log_file in log_files.items():
        if not log_file.exists():
            continue
        for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("{"):
                continue  # uvicorn and CLI lines are not events
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                event["node"] = node_name
                events.append(event)
    events.sort(key=lambda event: str(event.get("ts", "")))
    with merged_file.open("w", encoding="utf-8") as output:
        for event in events:
            output.write(json.dumps(event) + "\n")
    return events


def summarise_run(
    results: list[dict[str, Any]],
    events: list[dict[str, Any]],
    churn_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Questions, answer methods, latency, departures, repairs and the overrun share."""
    answered = [r for r in results if r.get("status") == "answered"]
    latencies_s = sorted(float(r["latency_s"]) for r in answered)
    departures = [e for e in events if e.get("event") == event_names.COORDINATOR_HOST_DEPARTED]
    silent = [e for e in departures if e.get("reason") == "silent"]
    repairs = [e for e in departures if e.get("reassigned")]
    padded_count = sum(1 for e in events if e.get("event") == PADDED_EVENT)
    overrun_count = sum(1 for e in events if e.get("event") == OVERRUN_EVENT)
    timed_count = padded_count + overrun_count
    overrun_share = overrun_count / timed_count if timed_count else 0.0
    return {
        "questions_sent": len(results),
        "questions_answered": len(answered),
        "questions_failed": sum(1 for r in results if r.get("status") == "failed"),
        "questions_skipped_no_node": sum(1 for r in results if r.get("status") == "skipped"),
        "methods": dict(Counter(str(r["method"]) for r in answered)),
        "latency_s": _describe(latencies_s),
        "node_stops": sum(1 for e in churn_events if e.get("action") == "stop"),
        "node_starts": sum(1 for e in churn_events if e.get("action") == "start"),
        "departures_detected_by_silence": len(silent),
        "departures_announced": len(departures) - len(silent),
        "repairs": len(repairs),
        "model_requests_timed": timed_count,
        "overruns": overrun_count,
        "overrun_share": round(overrun_share, 4),
        "is_overrun_share_acceptable": overrun_share < MAX_OVERRUN_SHARE,
    }


def _describe(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    p95_index = min(len(values) - 1, round(0.95 * (len(values) - 1)))
    return {
        "mean": round(statistics.fmean(values), 3),
        "median": round(statistics.median(values), 3),
        "p95": round(values[p95_index], 3),
        "max": round(values[-1], 3),
    }

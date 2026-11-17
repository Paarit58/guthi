"""Tests for merging node logs and summarising a run."""

import json
from pathlib import Path

from guthi.emulation.run_summary import merge_node_logs, summarise_run


def test_merges_json_lines_by_time_and_skips_other_lines(tmp_path: Path) -> None:
    a = tmp_path / "a.log"
    b = tmp_path / "b.log"
    a.write_text('starting\n{"ts": "2026-01-01T00:00:02Z", "event": "x"}\n', "utf-8")
    b.write_text('{"ts": "2026-01-01T00:00:01Z", "event": "y"}\n{broken\n', "utf-8")

    events = merge_node_logs({"a": a, "b": b, "gone": tmp_path / "none.log"}, tmp_path / "m.jsonl")

    assert [(e["node"], e["event"]) for e in events] == [("b", "y"), ("a", "x")]
    assert len((tmp_path / "m.jsonl").read_text("utf-8").splitlines()) == 2


def test_summarises_answers_departures_repairs_and_overruns() -> None:
    results = [
        {"status": "answered", "method": "combined", "latency_s": 9.0},
        {"status": "answered", "method": "agreed", "latency_s": 3.0},
        {"status": "failed"},
        {"status": "skipped"},
    ]
    events = [
        {"event": "coordinator.host.departed", "reason": "silent", "reassigned": ["n2"]},
        {"event": "coordinator.host.departed", "reason": "leave", "reassigned": []},
        *[{"event": "emulation.compute.padded"}] * 19,
        {"event": "emulation.compute.overrun"},
    ]

    summary = summarise_run(results, events, [{"action": "stop"}, {"action": "start"}])

    assert summary["questions_answered"] == 2
    assert summary["methods"] == {"combined": 1, "agreed": 1}
    assert summary["latency_s"]["median"] == 6.0
    assert summary["departures_detected_by_silence"] == 1
    assert summary["departures_announced"] == 1
    assert summary["repairs"] == 1
    assert summary["overrun_share"] == 0.05
    assert summary["is_overrun_share_acceptable"] is False
    assert json.dumps(summary)

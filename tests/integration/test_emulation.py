"""Step 7: a short emulation with real node processes, recorded answers and churn
(marked emulation; runs in CI on every OS)."""

from pathlib import Path

import pytest

from guthi.emulation.swarm_launcher import SwarmLauncher

pytestmark = pytest.mark.emulation

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


async def test_short_emulation_answers_questions(tmp_path: Path) -> None:
    launcher = SwarmLauncher(
        REPOSITORY_ROOT / "configs" / "scenarios" / "emulation_ci.yaml", runs_directory=tmp_path
    )

    summary = await launcher.run()

    print(summary)
    reachable = summary["questions_sent"] - summary["questions_skipped_no_node"]
    assert reachable > 10
    assert summary["questions_answered"] >= 0.8 * reachable
    assert summary["is_overrun_share_acceptable"]
    for name in ["summary.json", "events.jsonl", "results.jsonl", "churn.jsonl", "scenario.yaml"]:
        assert (launcher.run_directory / name).exists()

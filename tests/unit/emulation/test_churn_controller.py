"""Tests for ChurnController."""

import numpy as np

from guthi.emulation.churn_controller import ChurnAction, ChurnController, ChurnEvent

from tests.fakes import FakeClock


def plan(seed: int) -> list[ChurnEvent]:
    controller = ChurnController(np.random.default_rng(seed), mean_online_s=60, mean_offline_s=20)
    return controller.plan_events(["a", "b", "c"], duration_s=600)


def test_same_seed_gives_the_same_schedule() -> None:
    assert plan(42) == plan(42)
    assert plan(42) != plan(43)


def test_each_node_alternates_stop_and_start_within_the_duration() -> None:
    events = plan(1)

    assert events == sorted(events, key=lambda e: e.at_s)
    assert all(0 < e.at_s < 600 for e in events)
    for node_name in "abc":
        actions = [e.action for e in events if e.node_name == node_name]
        assert actions[0] is ChurnAction.STOP
        assert all(x != y for x, y in zip(actions, actions[1:], strict=False))


def test_offline_share_follows_the_means() -> None:
    controller = ChurnController(np.random.default_rng(3), mean_online_s=60, mean_offline_s=20)
    events = controller.plan_events(["n"], duration_s=200_000)
    offline_s = 0.0
    stopped_at = None
    for event in events:
        if event.action is ChurnAction.STOP:
            stopped_at = event.at_s
        elif stopped_at is not None:
            offline_s += event.at_s - stopped_at
            stopped_at = None

    assert 0.2 < offline_s / 200_000 < 0.3  # expected 20 / (60 + 20) = 25%


async def test_runs_events_at_their_times() -> None:
    clock = FakeClock()
    applied: list[tuple[float, str]] = []
    events = [ChurnEvent(5, "a", ChurnAction.STOP), ChurnEvent(9, "a", ChurnAction.START)]

    async def apply(event: ChurnEvent) -> None:
        applied.append((clock.now_s(), event.action))

    await ChurnController.run_events(events, clock, apply)

    assert applied == [(5, "stop"), (9, "start")]

"""Tests for RequestQueue."""

import asyncio

import pytest

from guthi.domain.errors import DeadlineExceededError
from guthi.services.host.request_queue import RequestQueue

from tests.fakes import FakeClock


async def test_runs_requests_and_returns_their_results() -> None:
    queue = RequestQueue(1, FakeClock(), estimate_answer_s=lambda: 1.0)
    queue.start()

    async def run() -> str:
        return "answer"

    assert await queue.submit(run, time_budget_s=10) == "answer"
    await queue.stop()


async def test_drops_request_when_deadline_cannot_be_met() -> None:
    queue = RequestQueue(1, FakeClock(), estimate_answer_s=lambda: 5.0)
    queue.start()

    async def run() -> str:
        return "too late"

    with pytest.raises(DeadlineExceededError):
        await queue.submit(run, time_budget_s=4.0)
    await queue.stop()


async def test_passes_errors_to_the_caller() -> None:
    queue = RequestQueue(1, FakeClock(), estimate_answer_s=lambda: 0.0)
    queue.start()

    async def run() -> str:
        raise ValueError("model failed")

    with pytest.raises(ValueError, match="model failed"):
        await queue.submit(run, time_budget_s=1)
    await queue.stop()


async def test_counts_waiting_and_running_requests() -> None:
    queue = RequestQueue(1, FakeClock(), estimate_answer_s=lambda: 0.0)
    queue.start()
    release = asyncio.Event()

    async def run() -> str:
        await release.wait()
        return "ok"

    tasks = [asyncio.create_task(queue.submit(run, time_budget_s=60)) for _ in range(3)]
    await asyncio.sleep(0.01)
    assert queue.queue_length == 3

    release.set()
    assert await asyncio.gather(*tasks) == ["ok", "ok", "ok"]
    assert queue.queue_length == 0
    await queue.stop()


async def test_fails_waiting_requests_when_stopped() -> None:
    queue = RequestQueue(1, FakeClock(), estimate_answer_s=lambda: 0.0)
    queue.start()
    release = asyncio.Event()

    async def run() -> str:
        await release.wait()
        return "ok"

    first = asyncio.create_task(queue.submit(run, time_budget_s=60))
    second = asyncio.create_task(queue.submit(run, time_budget_s=60))
    await asyncio.sleep(0.01)
    await queue.stop()

    with pytest.raises(DeadlineExceededError):
        await second
    first.cancel()

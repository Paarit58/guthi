"""One expert's request queue: a few workers, and requests that cannot finish are dropped."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from guthi.domain.errors import DeadlineExceededError
from guthi.ports.clock import Clock


@dataclass
class _Job:
    run: Callable[[], Awaitable[Any]]
    deadline_s: float  # on this node's clock
    future: asyncio.Future[Any]


class RequestQueue:
    """When a request reaches the front and its expected answer time would end after its
    deadline, it is dropped with DeadlineExceededError (the API replies 410 Gone)."""

    def __init__(
        self,
        worker_count: int,
        clock: Clock,
        estimate_answer_s: Callable[[], float],
    ) -> None:
        self._worker_count = worker_count
        self._clock = clock
        self._estimate_answer_s = estimate_answer_s
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._running_count = 0

    @property
    def queue_length(self) -> int:
        """Requests waiting or running (what the host announces)."""
        return self._queue.qsize() + self._running_count

    def start(self) -> None:
        """Start the workers."""
        if not self._workers:
            self._workers = [asyncio.create_task(self._work()) for _ in range(self._worker_count)]

    async def stop(self) -> None:
        """Stop the workers and fail every waiting request."""
        for worker in self._workers:
            worker.cancel()
        for worker in self._workers:
            with contextlib.suppress(asyncio.CancelledError):
                await worker
        self._workers = []
        while not self._queue.empty():
            job = self._queue.get_nowait()
            if not job.future.done():
                job.future.set_exception(DeadlineExceededError("the expert was unloaded"))

    async def submit(self, run: Callable[[], Awaitable[Any]], time_budget_s: float) -> Any:
        """Queue run() and return its result; it must finish within time_budget_s from now."""
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        await self._queue.put(_Job(run, self._clock.now_s() + time_budget_s, future))
        return await future

    async def _work(self) -> None:
        while True:
            job = await self._queue.get()
            if job.future.done():  # the caller gave up
                continue
            if self._clock.now_s() + self._estimate_answer_s() > job.deadline_s:
                job.future.set_exception(DeadlineExceededError("cannot finish before the deadline"))
                continue
            self._running_count += 1
            try:
                result = await job.run()
            except Exception as error:  # noqa: BLE001 - handed to the waiting caller
                if not job.future.done():
                    job.future.set_exception(error)
            else:
                if not job.future.done():
                    job.future.set_result(result)
            finally:
                self._running_count -= 1

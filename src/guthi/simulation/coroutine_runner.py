"""Run an async call that never waits (such as InMemoryRegistry) inside a SimPy process."""

from collections.abc import Coroutine
from typing import Any, TypeVar

ResultT = TypeVar("ResultT")


def run_without_waiting(call: Coroutine[Any, Any, ResultT]) -> ResultT:
    """Finish the coroutine at once and return its result; fail if it tries to wait."""
    try:
        call.send(None)
    except StopIteration as finished:
        return finished.value  # type: ignore[no-any-return]
    call.close()
    raise RuntimeError("this call waits, so it cannot run inside the simulation")

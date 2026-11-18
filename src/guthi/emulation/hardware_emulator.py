"""HardwareEmulator: make one shared model server look like a slower machine.

A virtual node holds each reply until compute_s x speed_factor has passed since the
request started, where compute_s is the model server's own measure of the work (Ollama's
prompt and answer time, or a trace's compute time). Padding can only add delay: when the
real time already exceeds the target (another node was using the shared Ollama), the
request is logged as an overrun.
"""

import structlog

from guthi.ports.clock import Clock
from guthi.ports.model_server import GenerateResult, ModelServer

OVERRUN_EVENT = "emulation.compute.overrun"
# Small HTTP and scheduling overheads are not overruns.
OVERRUN_TOLERANCE_RATIO = 1.05
OVERRUN_TOLERANCE_S = 0.1
PADDED_EVENT = "emulation.compute.padded"

logger = structlog.get_logger()


class HardwareEmulator:
    """A ModelServer wrapper that pads answers to the virtual node's speed."""

    def __init__(self, inner: ModelServer, clock: Clock, speed_factor: float) -> None:
        self._inner = inner
        self._clock = clock
        self._speed_factor = speed_factor
        self.request_count = 0
        self.overrun_count = 0

    async def ensure_loaded(self, ollama_model: str) -> None:
        await self._inner.ensure_loaded(ollama_model)

    async def unload(self, ollama_model: str) -> None:
        await self._inner.unload(ollama_model)

    async def loaded_models(self) -> list[str]:
        return await self._inner.loaded_models()

    async def generate(
        self, ollama_model: str, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> GenerateResult:
        """Generate, then wait until compute_s x speed_factor has passed in total."""
        started_s = self._clock.now_s()
        result = await self._inner.generate(ollama_model, system_prompt, user_prompt, max_tokens)
        real_s = self._clock.now_s() - started_s
        target_s = result.compute_s * self._speed_factor
        self.request_count += 1
        is_overrun = real_s > target_s * OVERRUN_TOLERANCE_RATIO + OVERRUN_TOLERANCE_S
        if is_overrun:
            self.overrun_count += 1
        elif target_s > real_s:
            await self._clock.sleep(target_s - real_s)
        logger.info(
            OVERRUN_EVENT if is_overrun else PADDED_EVENT,
            ollama_model=ollama_model,
            target_s=round(target_s, 3),
            real_s=round(real_s, 3),
            is_overrun=is_overrun,
        )
        return result.model_copy(update={"compute_s": max(target_s, real_s)})

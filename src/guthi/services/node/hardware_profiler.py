"""Measure this node: RAM, accelerator, memory it may use for models, and its speed."""

import platform
import statistics
import sys
from dataclasses import dataclass
from typing import Literal

import psutil

from guthi.domain.models.expert_type import ExpertVariant
from guthi.domain.models.node_profile import HardwareProfile
from guthi.ports.model_server import ModelServer

BENCHMARK_TOKENS = 64
BENCHMARK_RUNS = 3  # the median ignores warm-up and noise
BENCHMARK_PROMPT = "Count from 1 to 100, separated by commas."

# Share of memory that models may use, per kind of machine.
APPLE_SILICON_RAM_SHARE = 0.5
GPU_MEMORY_SHARE = 0.9
CPU_ONLY_RAM_SHARE = 0.4

Accelerator = Literal["metal", "cuda", "rocm", "cpu"]
OsName = Literal["darwin", "windows", "linux"]


@dataclass(frozen=True)
class HardwareOverrides:
    """Values that replace measurements (from settings; None means measure)."""

    accelerator: Accelerator | None = None
    gpu_memory_gb: float | None = None
    model_memory_gb: float | None = None
    tokens_per_s: float | None = None
    benchmark_model_memory_gb: float | None = None


class HardwareProfiler:
    """Builds the HardwareProfile a node posts and uses for its fit check."""

    def __init__(self, model_server: ModelServer) -> None:
        self._model_server = model_server

    async def profile_hardware(
        self,
        benchmark_variant: ExpertVariant,
        should_benchmark: bool,
        overrides: HardwareOverrides,
    ) -> HardwareProfile:
        """Measure memory and, if should_benchmark, speed on the smallest expert variant."""
        ram_gb = psutil.virtual_memory().total / 1024**3
        accelerator = overrides.accelerator or _detect_accelerator()
        model_memory_gb = overrides.model_memory_gb
        if model_memory_gb is None:
            model_memory_gb = compute_model_memory_gb(accelerator, ram_gb, overrides.gpu_memory_gb)

        tokens_per_s = overrides.tokens_per_s
        benchmark_model_memory_gb = (
            overrides.benchmark_model_memory_gb or benchmark_variant.memory_gb
        )
        if tokens_per_s is None:
            tokens_per_s = (
                await self.benchmark_tokens_per_s(benchmark_variant.ollama_model)
                if should_benchmark
                else 0.0
            )
        return HardwareProfile(
            os_name=_detect_os_name(),
            ram_gb=ram_gb,
            accelerator=accelerator,
            model_memory_gb=model_memory_gb,
            tokens_per_s=tokens_per_s,
            benchmark_model_memory_gb=benchmark_model_memory_gb,
        )

    async def benchmark_tokens_per_s(self, ollama_model: str) -> float:
        """Median speed of 3 runs of 64 tokens; 0 if the model produced nothing."""
        await self._model_server.ensure_loaded(ollama_model)
        speeds: list[float] = []
        for _ in range(BENCHMARK_RUNS):
            result = await self._model_server.generate(
                ollama_model, "", BENCHMARK_PROMPT, max_tokens=BENCHMARK_TOKENS
            )
            speeds.append(result.output_tokens / result.compute_s if result.compute_s else 0.0)
        return statistics.median(speeds)


def compute_model_memory_gb(
    accelerator: Accelerator, ram_gb: float, gpu_memory_gb: float | None
) -> float:
    """50% of RAM on Apple Silicon, 90% of GPU memory on NVIDIA/AMD, 40% of RAM on CPU."""
    if accelerator == "metal":
        return APPLE_SILICON_RAM_SHARE * ram_gb
    if accelerator in ("cuda", "rocm"):
        if gpu_memory_gb is None:
            raise ValueError("set hardware.gpu_memory_gb for a cuda or rocm node")
        return GPU_MEMORY_SHARE * gpu_memory_gb
    return CPU_ONLY_RAM_SHARE * ram_gb


def _detect_accelerator() -> Accelerator:
    """Apple Silicon uses Metal; GPUs elsewhere must be declared in the settings."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "metal"
    return "cpu"


def _detect_os_name() -> OsName:
    if sys.platform == "darwin":
        return "darwin"
    if sys.platform == "win32":
        return "windows"
    return "linux"

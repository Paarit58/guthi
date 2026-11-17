"""Tests for HardwareProfiler."""

import pytest

from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.domain.models.expert_type import ExpertVariant
from guthi.ports.model_server import GenerateResult
from guthi.services.node.hardware_profiler import (
    HardwareOverrides,
    HardwareProfiler,
    compute_model_memory_gb,
)

from tests.fakes import FakeClock

SMALLEST = ExpertVariant(ollama_model="qwen2-math:1.5b", memory_gb=1.0)


def test_uses_half_of_ram_on_apple_silicon() -> None:
    assert compute_model_memory_gb("metal", ram_gb=16, gpu_memory_gb=None) == 8.0


def test_uses_most_of_gpu_memory_on_nvidia() -> None:
    assert compute_model_memory_gb("cuda", ram_gb=32, gpu_memory_gb=12) == pytest.approx(10.8)


def test_uses_forty_percent_of_ram_on_cpu_only() -> None:
    assert compute_model_memory_gb("cpu", ram_gb=8, gpu_memory_gb=None) == pytest.approx(3.2)


def test_needs_gpu_memory_for_a_gpu_node() -> None:
    with pytest.raises(ValueError):
        compute_model_memory_gb("rocm", ram_gb=8, gpu_memory_gb=None)


async def test_benchmarks_the_median_of_three_runs() -> None:
    server = ReplayModelServer(
        {},
        FakeClock(),
        default_result=GenerateResult(text="1, 2", prompt_tokens=5, output_tokens=64, compute_s=2),
    )

    profile = await HardwareProfiler(server).profile_hardware(
        SMALLEST, should_benchmark=True, overrides=HardwareOverrides(accelerator="cpu")
    )

    assert profile.tokens_per_s == 32.0
    assert profile.benchmark_model_memory_gb == 1.0
    assert await server.loaded_models() == ["qwen2-math:1.5b"]


async def test_skips_benchmark_when_not_sharing_and_applies_overrides() -> None:
    profiler = HardwareProfiler(ReplayModelServer({}, FakeClock()))

    profile = await profiler.profile_hardware(
        SMALLEST,
        should_benchmark=False,
        overrides=HardwareOverrides(accelerator="metal", model_memory_gb=3.0),
    )

    assert profile.tokens_per_s == 0.0
    assert profile.model_memory_gb == 3.0
    assert profile.accelerator == "metal"

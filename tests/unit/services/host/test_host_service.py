"""Tests for HostService."""

import pytest

from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.errors import ExpertNotLoadedError
from guthi.domain.models.identifiers import ExpertTypeId, QuestionId
from guthi.ports.model_server import GenerateResult
from guthi.services.host.host_service import HostService

from tests.factories import make_assignment, make_host, make_mvp_catalogue_types
from tests.fakes import FakeClock

RESULT = GenerateResult(text="Answer: 4", prompt_tokens=5, output_tokens=50, compute_s=1.0)


class RecordingModelServer(ReplayModelServer):
    def __init__(self, clock: FakeClock) -> None:
        super().__init__({}, clock, default_result=RESULT)
        self.calls: list[str] = []

    async def ensure_loaded(self, ollama_model: str) -> None:
        self.calls.append(f"load {ollama_model}")
        await super().ensure_loaded(ollama_model)

    async def unload(self, ollama_model: str) -> None:
        self.calls.append(f"unload {ollama_model}")
        await super().unload(ollama_model)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def model_server(clock: FakeClock) -> RecordingModelServer:
    return RecordingModelServer(clock)


@pytest.fixture
def registry(clock: FakeClock) -> InMemoryRegistry:
    return InMemoryRegistry(clock)


@pytest.fixture
def host(
    clock: FakeClock, model_server: RecordingModelServer, registry: InMemoryRegistry
) -> HostService:
    return HostService(
        profile=make_host("h1"),
        catalogue=ExpertCatalogue(make_mvp_catalogue_types()),
        model_server=model_server,
        registry=registry,
        clock=clock,
        safety_cap_tokens=1024,
    )


async def test_rejects_an_expert_it_does_not_run(host: HostService) -> None:
    with pytest.raises(ExpertNotLoadedError):
        await host.generate(QuestionId("q"), ExpertTypeId("math"), "", "2 + 2?", 10)


async def test_loads_new_expert_before_unloading_the_old_one(
    host: HostService, model_server: RecordingModelServer
) -> None:
    await host.apply_assignment(make_assignment("h1", "math"), plan_version=1)
    await host.apply_assignment(make_assignment("h1", "code"), plan_version=2)

    assert model_server.calls == ["load math:model", "load code:model", "unload math:model"]
    assert host.plan_version == 2
    await host.stop()


async def test_ignores_an_older_plan(host: HostService) -> None:
    await host.apply_assignment(make_assignment("h1", "math"), plan_version=3)
    await host.apply_assignment(make_assignment("h1", "code"), plan_version=2)

    assert host.assignment is not None
    assert host.assignment.expert_type_id == "math"
    await host.stop()


async def test_announces_the_loaded_expert(host: HostService, registry: InMemoryRegistry) -> None:
    await host.apply_assignment(make_assignment("h1", "math"), plan_version=1)

    entries = await registry.get("experts/math")

    assert entries["h1"]["queue_length"] == 0
    assert entries["h1"]["plan_version"] == 1
    await host.stop()


async def test_answers_and_learns_its_real_speed(host: HostService) -> None:
    await host.apply_assignment(make_assignment("h1", "math"), plan_version=1)
    first = host.build_announcement()

    answer = await host.generate(QuestionId("q"), ExpertTypeId("math"), "", "2 + 2?", 60)

    assert answer.text == "Answer: 4"
    assert answer.latency_s == pytest.approx(1.0)
    second = host.build_announcement()
    assert first is not None and second is not None
    assert second.tokens_per_s < first.tokens_per_s  # 50 tokens/s measured vs 200 estimated
    assert host.build_status()["loaded_models"] == ["math:model"]
    await host.stop()

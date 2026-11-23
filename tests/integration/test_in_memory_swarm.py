"""End to end in one process: coordinator, 3 hosts, a slow node and a client (step 5)."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from guthi.domain.errors import TransportError
from guthi.domain.models.answer import AnswerMethod
from guthi.domain.models.node_profile import Role
from guthi.domain.registry_keys import build_experts_key

from tests.integration.in_process_swarm import InProcessSwarm, result

PENS = "Pens cost Rs 15 each and I buy 12 with a 10% discount. How much do I pay?"
TWO_PLUS_TWO = "What is 2 + 2?"
COMBINED_TEXT = "Each pen costs Rs 13.5 after the discount, so 12 cost Rs 162.\nAnswer: 162"

RECORDINGS = {
    ("qwen2-math:1.5b", PENS): result("12 x 15 = 180, minus 10% = 162.\nAnswer: 162"),
    ("qwen3:4b-instruct", PENS): result("12 pens at Rs 15 cost Rs 180.\nAnswer: 180"),
    ("qwen2-math:1.5b", TWO_PLUS_TWO): result("2 + 2 = 4\nAnswer: 4"),
    ("qwen3:4b-instruct", TWO_PLUS_TWO): result("Two plus two is four.\nAnswer: 4"),
}


@pytest.fixture
async def swarm(tmp_path: Path) -> AsyncIterator[InProcessSwarm]:
    """Coordinator (client-only), then a combiner host, a general host and a math host."""
    swarm = InProcessSwarm(dict(RECORDINGS), tmp_path)
    _record_combiner_answer(swarm, PENS)  # the combiner runs qwen3:4b-instruct too
    await swarm.start_node("coord", coordinator=True, roles=["client"])
    yield swarm
    await swarm.stop()


async def start_hosts(swarm: InProcessSwarm) -> None:
    await swarm.start_node("combiner-host")  # combiners first
    await swarm.start_node("general-host")  # then the first gap: general
    await swarm.start_node("math-host")  # then math
    for runtime in swarm.runtimes:
        if runtime.question_service is not None:
            await runtime._registry_cache.refresh()


async def test_hosts_receive_assignments_by_the_placement_rule(swarm: InProcessSwarm) -> None:
    await start_hosts(swarm)

    coordinator = swarm.runtimes[0].coordinator_service
    assert coordinator is not None
    by_node = {a.node_id: a.expert_type_id for a in coordinator.plan.assignments}
    assert by_node == {"combiner-host": "combiner", "general-host": "general", "math-host": "math"}
    announced = await swarm.registry.get(build_experts_key("math"))  # type: ignore[arg-type]
    assert set(announced) == {"math-host"}


async def test_too_slow_host_stays_client_only(swarm: InProcessSwarm) -> None:
    slow = await swarm.start_node("slow-laptop", hardware={"tokens_per_s": 5.0})

    assert slow.profile is not None
    assert slow.profile.roles == frozenset({Role.CLIENT})
    coordinator = swarm.runtimes[0].coordinator_service
    assert coordinator is not None
    assert coordinator.plan.assignments == []


async def test_math_question_returns_a_combined_answer(swarm: InProcessSwarm) -> None:
    await start_hosts(swarm)
    client = await swarm.start_node("client", share=False)
    question_service = client.question_service
    assert question_service is not None

    answer = await question_service.ask(PENS)

    assert answer.method is AnswerMethod.COMBINED
    assert answer.text == COMBINED_TEXT
    assert sorted(answer.experts_answered) == ["general", "math"]


async def test_agreeing_experts_skip_the_combiner(swarm: InProcessSwarm) -> None:
    await start_hosts(swarm)
    client = await swarm.start_node("client", share=False)
    assert client.question_service is not None

    answer = await client.question_service.ask(TWO_PLUS_TWO)

    assert answer.method is AnswerMethod.AGREED
    assert answer.text == "2 + 2 = 4\nAnswer: 4"  # the best-matching expert: math


async def test_retries_the_next_host_when_the_chosen_one_has_left(
    swarm: InProcessSwarm,
) -> None:
    await start_hosts(swarm)
    # Only math (1.0 GB) fits 1.05 GB, so this host becomes a second, slower math copy.
    await swarm.start_node("math-backup", hardware={"tokens_per_s": 150.0, "model_memory_gb": 1.05})
    client = await swarm.start_node("client", share=False)
    assert client.question_service is not None
    math_host = swarm.runtimes[3]
    swarm.transport.unreachable_addresses.add(math_host.address)  # left; still announced
    swarm.recordings[("qwen2-math:1.5b", TWO_PLUS_TWO)] = RECORDINGS[
        ("qwen2-math:1.5b", TWO_PLUS_TWO)
    ]

    answer = await client.question_service.ask(TWO_PLUS_TWO)

    assert answer.method is AnswerMethod.AGREED
    assert sorted(answer.experts_answered) == ["general", "math"]


async def test_host_drops_a_request_it_cannot_finish_in_time(swarm: InProcessSwarm) -> None:
    await start_hosts(swarm)
    math_host = swarm.runtimes[3]

    with pytest.raises(TransportError) as error:
        await swarm.transport.call(
            math_host.address,
            "/v1/generate",
            {
                "question_id": "q-late",
                "expert_type_id": "math",
                "system_prompt": "",
                "user_prompt": TWO_PLUS_TWO,
                "time_budget_s": 0.5,  # 250 tokens at the host's speed take longer
            },
            timeout_s=5,
        )

    assert error.value.status_code == 410


async def test_host_replies_409_for_an_expert_it_does_not_run(swarm: InProcessSwarm) -> None:
    from guthi.domain.errors import ExpertNotLoadedError

    await start_hosts(swarm)

    with pytest.raises(ExpertNotLoadedError):
        await swarm.transport.call(
            swarm.runtimes[3].address,
            "/v1/generate",
            {
                "question_id": "q",
                "expert_type_id": "medical",
                "system_prompt": "",
                "user_prompt": "fever?",
                "time_budget_s": 10,
            },
            timeout_s=5,
        )


async def test_departure_of_only_copy_is_repaired(swarm: InProcessSwarm) -> None:
    await start_hosts(swarm)
    await swarm.start_node("code-host")
    await swarm.start_node("medical-host")
    await swarm.start_node("spare")  # every gap is filled: a second general
    math_host = swarm.runtimes[3]
    coordinator = swarm.runtimes[0].coordinator_service
    assert coordinator is not None

    await math_host.stop()
    swarm.runtimes.remove(math_host)

    by_node = {a.node_id: a.expert_type_id for a in coordinator.plan.assignments}
    assert by_node["spare"] == "general"
    assert "math-host" not in by_node
    assert by_node["general-host"] == "math"  # general still has a copy on spare
    assert coordinator.plan.missing == {}
    general_host = swarm.runtimes[2].host_service
    assert general_host is not None
    for _ in range(50):  # /v1/assign loads in the background
        if general_host.assignment and general_host.assignment.expert_type_id == "math":
            break
        await asyncio.sleep(0.01)
    assert general_host.assignment is not None
    assert general_host.assignment.expert_type_id == "math"


def _record_combiner_answer(swarm: InProcessSwarm, question: str) -> None:
    """Record the combiner's answer for whatever prompt it receives about this question."""

    math_text = RECORDINGS[("qwen2-math:1.5b", question)].text
    general_text = RECORDINGS[("qwen3:4b-instruct", question)].text
    for combiner_model in ("qwen3:4b-instruct", "qwen2.5:7b"):  # whichever variant the host runs
        _record_combiner_answer_for(swarm, question, math_text, general_text, combiner_model)


def _record_combiner_answer_for(
    swarm: InProcessSwarm, question: str, math_text: str, general_text: str, model: str
) -> None:
    from guthi.domain.combining.combiner_prompt import build_combiner_prompt
    from guthi.domain.models.identifiers import ExpertTypeId

    for answers in (
        [(ExpertTypeId("math"), math_text), (ExpertTypeId("general"), general_text)],
        [(ExpertTypeId("general"), general_text), (ExpertTypeId("math"), math_text)],
    ):
        prompt = build_combiner_prompt(question, answers)
        swarm.recordings[(model, prompt.user_prompt)] = result(COMBINED_TEXT)


async def test_accuracy_routing_asks_the_most_accurate_models(tmp_path: Path) -> None:
    """routing.method accuracy: the team comes from catalogue/routing/profile.json (D69)."""
    import shutil

    from guthi.domain.models.routing_profile import ClusterProfile, RoutingProfile

    from tests.integration import in_process_swarm

    catalogue_dir = tmp_path / "catalogue"
    shutil.copytree(in_process_swarm.CATALOGUE_FILE.parent, catalogue_dir)
    profile = RoutingProfile(
        embedder_model="keyword",
        models=["qwen3:4b-instruct", "qwen2-math:1.5b"],
        overall_accuracy_by_model={"qwen3:4b-instruct": 0.8, "qwen2-math:1.5b": 0.5},
        # KeywordEmbedder dimensions: math, code, medical, general. Numbers -> math cluster.
        clusters=[
            ClusterProfile(
                centroid=[1.0, 0.0, 0.0, 0.0],
                question_count=20,
                accuracy_by_model={"qwen3:4b-instruct": 0.85, "qwen2-math:1.5b": 0.95},
            )
        ],
        unfamiliar_below_similarity=0.5,
    )
    (catalogue_dir / "routing").mkdir()
    (catalogue_dir / "routing" / "profile.json").write_text(profile.model_dump_json(), "utf-8")

    swarm = InProcessSwarm(
        dict(RECORDINGS), tmp_path / "nodes", catalogue_file=catalogue_dir / "experts.yaml"
    )
    _record_combiner_answer(swarm, PENS)
    await swarm.start_node("coord", coordinator=True, roles=["client"])
    await start_hosts(swarm)
    client = await swarm.start_node(
        "client", share=False, routing={"method": "accuracy", "team_size": 2}
    )
    assert client.question_service is not None

    answer = await client.question_service.ask(PENS)

    assert sorted(answer.experts_asked) == ["general", "math"]  # both pool models, best first
    assert answer.method is AnswerMethod.COMBINED
    await swarm.stop()

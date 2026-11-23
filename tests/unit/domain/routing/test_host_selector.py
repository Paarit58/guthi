"""Tests for HostSelector, including the missing-type rule."""

import pytest

from guthi.domain.errors import NoHostAvailableError
from guthi.domain.models.identifiers import ExpertTypeId, NodeId
from guthi.domain.routing.host_selector import HostSelector
from guthi.domain.routing.latency_estimator import LatencyEstimator

from tests.factories import make_announcement

ANSWER_TOKENS = {
    ExpertTypeId(name): 250 for name in ["general", "math", "code", "medical", "combiner"]
}


def ids(*names: str) -> list[ExpertTypeId]:
    return [ExpertTypeId(name) for name in names]


@pytest.fixture
def selector() -> HostSelector:
    return HostSelector(LatencyEstimator())


def test_picks_the_host_with_the_lowest_estimate(selector: HostSelector) -> None:
    choices = selector.select_hosts(
        selected_expert_type_ids=ids("math"),
        scores={ExpertTypeId("math"): 0.82},
        announcements=[
            make_announcement("e", "math", queue_length=0, tokens_per_s=50),
            make_announcement("c", "math", region_id="del", queue_length=2, tokens_per_s=80),
        ],
        network_delays_s={NodeId("e"): 0.01, NodeId("c"): 0.05},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids=set(),
    )

    assert [(c.expert_type_id, c.node_id) for c in choices] == [("math", "e")]
    assert choices[0].estimated_latency_s == pytest.approx(5.01)
    assert choices[0].address == "http://e:8100"


def test_skips_a_host_over_the_budget(selector: HostSelector) -> None:
    choices = selector.select_hosts(
        selected_expert_type_ids=ids("math", "general"),
        scores={ExpertTypeId("math"): 0.8, ExpertTypeId("general"): 0.5},
        announcements=[
            make_announcement("slow", "math", queue_length=3, tokens_per_s=50),  # 20 s
            make_announcement("ok", "math", queue_length=1, tokens_per_s=50),  # 10 s
            make_announcement("g", "general"),
        ],
        network_delays_s={},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids=set(),
    )

    assert {c.expert_type_id: c.node_id for c in choices} == {"math": "ok", "general": "g"}


def test_skips_hosts_in_the_penalty_box(selector: HostSelector) -> None:
    choices = selector.select_hosts(
        selected_expert_type_ids=ids("math"),
        scores={ExpertTypeId("math"): 0.8},
        announcements=[make_announcement("fast", "math"), make_announcement("other", "math")],
        network_delays_s={NodeId("other"): 1.0},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids={NodeId("fast")},
    )

    assert [c.node_id for c in choices] == ["other"]


def test_replaces_a_type_without_host_by_general_first(selector: HostSelector) -> None:
    choices = selector.select_hosts(
        selected_expert_type_ids=ids("medical", "math"),
        scores={
            ExpertTypeId("medical"): 0.8,
            ExpertTypeId("math"): 0.7,
            ExpertTypeId("code"): 0.6,
            ExpertTypeId("general"): 0.3,
        },
        announcements=[
            make_announcement("m", "math"),
            make_announcement("c", "code"),
            make_announcement("g", "general"),
        ],
        network_delays_s={},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids=set(),
    )

    assert [c.expert_type_id for c in choices] == ["math", "general"]


def test_replaces_a_type_without_host_by_next_best_when_general_unreachable(
    selector: HostSelector,
) -> None:
    choices = selector.select_hosts(
        selected_expert_type_ids=ids("medical", "general"),
        scores={
            ExpertTypeId("medical"): 0.8,
            ExpertTypeId("general"): 0.7,
            ExpertTypeId("code"): 0.3,
            ExpertTypeId("math"): 0.5,
        },
        announcements=[
            make_announcement("g", "general"),
            make_announcement("c", "code"),
            make_announcement("m", "math"),
        ],
        network_delays_s={},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids=set(),
    )

    assert [c.expert_type_id for c in choices] == ["general", "math"]


def test_never_adds_the_combiner_as_a_replacement(selector: HostSelector) -> None:
    choices = selector.select_hosts(
        selected_expert_type_ids=ids("math", "general"),
        scores={ExpertTypeId("math"): 0.8, ExpertTypeId("general"): 0.5},
        announcements=[make_announcement("m", "math"), make_announcement("x", "combiner")],
        network_delays_s={},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids=set(),
    )

    assert [c.expert_type_id for c in choices] == ["math"]


def test_raises_when_no_expert_can_be_reached(selector: HostSelector) -> None:
    with pytest.raises(NoHostAvailableError):
        selector.select_hosts(
            selected_expert_type_ids=ids("math", "general"),
            scores={ExpertTypeId("math"): 0.8},
            announcements=[make_announcement("m", "math", queue_length=10)],
            network_delays_s={},
            avg_answer_tokens=ANSWER_TOKENS,
            time_budget_s=14.0,
            excluded_node_ids=set(),
        )


def test_selects_one_combiner_within_the_reserve(selector: HostSelector) -> None:
    choice = selector.select_combiner_host(
        announcements=[
            make_announcement("far", "combiner", tokens_per_s=60),
            make_announcement("near", "combiner", tokens_per_s=60),
            make_announcement("m", "math", tokens_per_s=500),
        ],
        network_delays_s={NodeId("far"): 0.5, NodeId("near"): 0.01},
        combiner_type_ids=ids("combiner"),
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=6.0,
        excluded_node_ids=set(),
    )

    assert choice is not None
    assert choice.node_id == "near"


def test_selects_no_combiner_when_none_fits_the_reserve(selector: HostSelector) -> None:
    choice = selector.select_combiner_host(
        announcements=[make_announcement("slow", "combiner", tokens_per_s=20)],
        network_delays_s={},
        combiner_type_ids=ids("combiner"),
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=6.0,
        excluded_node_ids=set(),
    )

    assert choice is None


def test_adds_no_replacement_when_one_type_is_enough() -> None:
    selector = HostSelector(LatencyEstimator(), min_expert_types=1)

    choices = selector.select_hosts(
        selected_expert_type_ids=ids("math"),
        scores={ExpertTypeId("math"): 0.8, ExpertTypeId("general"): 0.5},
        announcements=[make_announcement("m", "math"), make_announcement("g", "general")],
        network_delays_s={},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids=set(),
    )

    assert [c.expert_type_id for c in choices] == ["math"]


def test_picks_hosts_for_ranked_models_and_skips_unreachable_ones() -> None:
    selector = HostSelector(LatencyEstimator())
    announcements = [
        make_announcement("a", "general").model_copy(update={"ollama_model": "qwen3:4b"}),
        make_announcement("b", "math", queue_length=10).model_copy(
            update={"ollama_model": "qwen2-math"}
        ),
        make_announcement("c", "medical").model_copy(update={"ollama_model": "medgemma"}),
    ]

    choices = selector.select_hosts_for_models(
        ranked_models=["qwen2-math", "qwen3:4b", "medgemma"],
        team_size=2,
        announcements=announcements,
        network_delays_s={},
        avg_answer_tokens=ANSWER_TOKENS,
        time_budget_s=14.0,
        excluded_node_ids=set(),
    )

    # qwen2-math's only host is too busy (11 x 5 s), so the next best models are taken.
    assert [(c.ollama_model, c.node_id) for c in choices] == [("qwen3:4b", "a"), ("medgemma", "c")]
    assert choices[0].expert_type_id == "general"


def test_raises_when_no_ranked_model_is_reachable() -> None:
    with pytest.raises(NoHostAvailableError):
        HostSelector(LatencyEstimator()).select_hosts_for_models(
            ranked_models=["absent"],
            team_size=2,
            announcements=[],
            network_delays_s={},
            avg_answer_tokens=ANSWER_TOKENS,
            time_budget_s=14.0,
            excluded_node_ids=set(),
        )

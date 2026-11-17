"""Tests for the models posted to the DHT: announcements, plan and demand stats."""

import pytest
from pydantic import ValidationError

from guthi.domain.models.demand_stats import DemandStats
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.models.placement_plan import Assignment, PlacementPlan


def test_announcement_rejects_negative_queue_length() -> None:
    with pytest.raises(ValidationError):
        ExpertAnnouncement(
            node_id=NodeId("node-a"),
            address="http://127.0.0.1:8101",
            region_id=RegionId("ktm"),
            expert_type_id=ExpertTypeId("math"),
            ollama_model="qwen2-math:1.5b",
            queue_length=-1,
            tokens_per_s=50.0,
            plan_version=3,
        )


def test_plan_lists_missing_types_per_region() -> None:
    plan = PlacementPlan(
        version=2,
        assignments=[
            Assignment(
                node_id=NodeId("node-a"),
                expert_type_id=ExpertTypeId("combiner"),
                ollama_model="qwen3:4b",
            )
        ],
        missing={RegionId("ktm"): [ExpertTypeId("medical")]},
    )

    restored = PlacementPlan.model_validate_json(plan.model_dump_json())

    assert restored.missing == {RegionId("ktm"): [ExpertTypeId("medical")]}
    assert restored.schema_version == 1


def test_plan_has_nothing_missing_by_default() -> None:
    assert PlacementPlan(version=0, assignments=[]).missing == {}


def test_demand_stats_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        DemandStats(
            node_id=NodeId("node-a"),
            region_id=RegionId("ktm"),
            questions_per_type={ExpertTypeId("math"): -3},
        )


def test_dht_models_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        DemandStats.model_validate(
            {"node_id": "n", "region_id": "ktm", "questions_per_type": {}, "extra": 1}
        )

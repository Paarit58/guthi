"""Tests for NodeProfile and HardwareProfile."""

import pytest
from pydantic import ValidationError

from guthi.domain.models.identifiers import NodeId, RegionId
from guthi.domain.models.node_profile import HardwareProfile, NodeProfile, Role


def make_hardware(**changes: object) -> HardwareProfile:
    values: dict[str, object] = {
        "os_name": "darwin",
        "ram_gb": 16.0,
        "accelerator": "metal",
        "model_memory_gb": 8.0,
        "tokens_per_s": 40.0,
        "benchmark_model_memory_gb": 1.0,
    }
    values.update(changes)
    return HardwareProfile.model_validate(values)


def test_round_trips_through_json_when_valid() -> None:
    profile = NodeProfile(
        node_id=NodeId("node-a"),
        address="http://127.0.0.1:8100",
        region_id=RegionId("ktm"),
        roles=frozenset({Role.CLIENT, Role.HOST}),
        share=True,
        hardware=make_hardware(),
    )

    restored = NodeProfile.model_validate_json(profile.model_dump_json())

    assert restored == profile
    assert restored.schema_version == 1


def test_rejects_negative_memory_when_profiling_hardware() -> None:
    with pytest.raises(ValidationError):
        make_hardware(model_memory_gb=-1.0)


def test_rejects_unknown_accelerator() -> None:
    with pytest.raises(ValidationError):
        make_hardware(accelerator="tpu")


def test_rejects_empty_node_id() -> None:
    with pytest.raises(ValidationError):
        NodeProfile(
            node_id=NodeId(""),
            address="http://127.0.0.1:8100",
            region_id=RegionId("ktm"),
            roles=frozenset({Role.CLIENT}),
            share=False,
            hardware=make_hardware(),
        )


def test_is_immutable_when_created() -> None:
    hardware = make_hardware()

    with pytest.raises(ValidationError):
        hardware.ram_gb = 1.0  # type: ignore[misc]

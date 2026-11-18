"""Tests for loading node settings, scenarios and the expert catalogue from files."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from guthi.config.node_settings import NodeSettings
from guthi.config.settings_loader import (
    load_example_questions,
    load_expert_catalogue,
    load_node_settings,
    load_scenario_settings,
)
from guthi.domain.models.expert_type import ExpertRole
from guthi.domain.models.node_profile import Role

MVP_TYPE_IDS = ["general", "math", "code", "medical", "combiner"]


def write_yaml(folder: Path, text: str) -> Path:
    path = folder / "node.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_match_example_config(repository_root: Path) -> None:
    from_file = load_node_settings(repository_root / "configs" / "node.example.yaml")

    assert from_file == NodeSettings()


def test_loads_values_from_yaml(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "port: 8200\nroles: [client]\nrouting:\n  deadline_s: 25\n")

    settings = load_node_settings(path)

    assert settings.port == 8200
    assert settings.roles == frozenset({Role.CLIENT})
    assert settings.routing.deadline_s == 25
    assert settings.routing.combiner_reserve_s == 6


def test_environment_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_yaml(tmp_path, "port: 8200\nrouting:\n  deadline_s: 25\n")
    monkeypatch.setenv("GUTHI_PORT", "8101")
    monkeypatch.setenv("GUTHI_ROUTING__DEADLINE_S", "30")

    settings = load_node_settings(path)

    assert settings.port == 8101
    assert settings.routing.deadline_s == 30
    assert settings.routing.selection_ratio == 0.8


def test_explicit_overrides_beat_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GUTHI_REGION_ID", "pkr")

    settings = load_node_settings(None, overrides={"region_id": "del"})

    assert settings.region_id == "del"


def test_rejects_unknown_field(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_node_settings(write_yaml(tmp_path, "prot: 8200\n"))


def test_rejects_combiner_reserve_longer_than_deadline(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "routing:\n  deadline_s: 5\n  combiner_reserve_s: 6\n")

    with pytest.raises(ValidationError):
        load_node_settings(path)


def test_loads_all_five_mvp_types(repository_root: Path) -> None:
    catalogue = load_expert_catalogue(repository_root / "catalogue" / "experts.yaml")

    assert [t.expert_type_id for t in catalogue.list_expert_types()] == MVP_TYPE_IDS
    assert [t.expert_type_id for t in catalogue.list_combiners()] == ["combiner"]
    assert catalogue.get_expert_type("math").variants[0].ollama_model == "qwen2-math:1.5b"  # type: ignore[arg-type]


def test_every_expert_has_50_distinct_examples(repository_root: Path) -> None:
    catalogue_file = repository_root / "catalogue" / "experts.yaml"
    catalogue = load_expert_catalogue(catalogue_file)

    for expert_type in catalogue.list_experts():
        questions = load_example_questions(catalogue_file, expert_type)
        assert len(questions) == 50, expert_type.expert_type_id
        assert len(set(questions)) == 50, expert_type.expert_type_id


def test_combiner_has_no_examples(repository_root: Path) -> None:
    catalogue_file = repository_root / "catalogue" / "experts.yaml"
    combiner = load_expert_catalogue(catalogue_file).list_combiners()[0]

    assert combiner.role is ExpertRole.COMBINER
    assert load_example_questions(catalogue_file, combiner) == []


def test_loads_scenario(tmp_path: Path) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text(
        """
mode: emulate
seed: 42
duration_s: 1800
nodes:
  - {count: 1, region_id: ktm, hardware: mac_16, coordinator: true, churn: false}
  - {count: 2, region_id: pkr, hardware: cpu_laptop}
churn: {mean_online_s: 1200, mean_offline_s: 300}
workload:
  rate_per_s: 0.2
  question_source: catalogue_examples
  region_mix: {ktm: 0.5, pkr: 0.5}
placement: {policy: gap_filling}
""",
        encoding="utf-8",
    )

    scenario = load_scenario_settings(path)

    assert scenario.seed == 42
    assert sum(group.count for group in scenario.nodes) == 3
    assert scenario.nodes[1].churn


def test_rejects_scenario_without_exactly_one_coordinator(tmp_path: Path) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text(
        """
mode: emulate
seed: 1
duration_s: 60
nodes:
  - {count: 2, region_id: ktm, hardware: mac_16}
churn: {mean_online_s: 1200, mean_offline_s: 300}
workload: {rate_per_s: 0.2, question_source: catalogue_examples, region_mix: {ktm: 1.0}}
placement: {policy: gap_filling}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="coordinator"):
        load_scenario_settings(path)


def test_loads_shipped_scenarios_regions_and_hardware_classes(repository_root: Path) -> None:
    from guthi.config.settings_loader import load_hardware_classes, load_region_delays

    for name in ["emulation_small", "emulation_ci"]:
        scenario = load_scenario_settings(
            repository_root / "configs" / "scenarios" / f"{name}.yaml"
        )
        assert scenario.mode == "emulate"
    delays = load_region_delays(repository_root / "configs" / "regions.yaml")
    assert delays[("ktm", "fra")] == 180  # type: ignore[index]
    assert len(delays) == 16
    classes = load_hardware_classes(repository_root / "configs" / "hardware_classes.yaml")
    assert classes.classes["cpu_laptop"].speed_factor == 4.0

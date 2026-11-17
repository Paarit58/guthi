"""Turn YAML files and GUTHI_ environment variables into validated settings and the catalogue."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import EnvSettingsSource

from guthi.config.node_settings import NodeSettings
from guthi.config.scenario_settings import ScenarioSettings
from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_type import ExpertType


def load_node_settings(
    config_file: Path | None, overrides: Mapping[str, Any] | None = None
) -> NodeSettings:
    """Load node settings: YAML file, then GUTHI_ environment variables, then overrides.

    Later sources win; nested sections are merged field by field.
    """
    file_values = _read_yaml_mapping(config_file) if config_file is not None else {}
    environment_values = EnvSettingsSource(NodeSettings)()
    merged = _merge_nested(_merge_nested(file_values, environment_values), dict(overrides or {}))
    return NodeSettings(**merged)


def load_scenario_settings(scenario_file: Path) -> ScenarioSettings:
    """Load and validate one scenario file."""
    return ScenarioSettings.model_validate(_read_yaml_mapping(scenario_file))


def load_expert_types(catalogue_file: Path) -> list[ExpertType]:
    """Read catalogue/experts.yaml into ExpertType objects, in file order."""
    entries = _read_yaml_mapping(catalogue_file).get("experts", [])
    if not isinstance(entries, list):
        raise ValueError(f"{catalogue_file}: 'experts' must be a list")
    return [ExpertType.model_validate(_to_expert_type_fields(entry)) for entry in entries]


def load_expert_catalogue(catalogue_file: Path) -> ExpertCatalogue:
    """Read catalogue/experts.yaml into an ExpertCatalogue."""
    return ExpertCatalogue(load_expert_types(catalogue_file))


def load_example_questions(catalogue_file: Path, expert_type: ExpertType) -> list[str]:
    """Return the example questions of one type, one per non-empty line; none for combiners."""
    if expert_type.examples_file is None:
        return []
    examples_path = catalogue_file.parent / expert_type.examples_file
    lines = examples_path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level is a mapping; an empty file gives {}."""
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ValueError(f"{path}: the top level must be a mapping")
    return content


def _to_expert_type_fields(entry: Any) -> dict[str, Any]:
    """Map the short YAML keys (id, ollama) to ExpertType field names."""
    if not isinstance(entry, dict):
        raise ValueError(f"catalogue entry must be a mapping, got {entry!r}")
    fields = dict(entry)
    if "id" in fields:
        fields["expert_type_id"] = fields.pop("id")
    fields["variants"] = [
        {("ollama_model" if key == "ollama" else key): value for key, value in variant.items()}
        for variant in fields.get("variants", [])
    ]
    return fields


def _merge_nested(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Return base updated by update, merging nested mappings instead of replacing them."""
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_nested(merged[key], value)
        else:
            merged[key] = value
    return merged

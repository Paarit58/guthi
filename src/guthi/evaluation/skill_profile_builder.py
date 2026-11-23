"""Build each expert type's skill profile from its default variant's calibration traces,
and read and write them as catalogue/skills/<type>.json."""

from pathlib import Path

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.identifiers import ExpertTypeId
from guthi.domain.models.skill_profile import SkillProfile
from guthi.evaluation.trace_store import TraceStore


def build_skill_profiles(
    store: TraceStore, catalogue: ExpertCatalogue
) -> dict[ExpertTypeId, SkillProfile]:
    """One profile per expert type over every calibration question, in a fixed order.

    The default variant is the smallest (decisions D45); a question without a trace
    counts as wrong.
    """
    question_ids = sorted(q.question_id for q in store.load_questions() if q.split == "calibration")
    profiles: dict[ExpertTypeId, SkillProfile] = {}
    for expert_type in catalogue.list_experts():
        records = {
            r.question_id: r
            for r in store.load_expert_records(expert_type.variants[0].ollama_model)
        }
        profiles[expert_type.expert_type_id] = SkillProfile.from_results(
            expert_type.expert_type_id,
            question_ids,
            [bool(records.get(q) and records[q].is_correct) for q in question_ids],
        )
    return profiles


def write_skill_profiles(profiles: dict[ExpertTypeId, SkillProfile], directory: Path) -> list[Path]:
    """Write catalogue/skills/<type>.json."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for expert_type_id, profile in profiles.items():
        path = directory / f"{expert_type_id}.json"
        path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        written.append(path)
    return written


def read_skill_profiles(directory: Path) -> dict[ExpertTypeId, SkillProfile]:
    """Read every profile in the folder (empty if it does not exist)."""
    if not directory.exists():
        return {}
    profiles = [
        SkillProfile.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]
    return {profile.expert_type_id: profile for profile in profiles}

"""Tests for building, writing and publishing skill profiles."""

from pathlib import Path

from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.config.settings_loader import load_expert_catalogue
from guthi.domain.models.identifiers import NodeId
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.gap_filling_policy import GapFillingPolicy
from guthi.domain.placement.missing_type_finder import MissingTypeFinder
from guthi.domain.placement.repair_planner import RepairPlanner
from guthi.evaluation.skill_profile_builder import (
    build_skill_profiles,
    read_skill_profiles,
    write_skill_profiles,
)
from guthi.services.coordinator.coordinator_service import CoordinatorService
from guthi.services.coordinator.demand_tracker import DemandTracker

from tests.fakes import FakeClock
from tests.synthetic_traces import write_synthetic_traces

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CATALOGUE_FILE = REPOSITORY_ROOT / "catalogue" / "experts.yaml"


def test_builds_a_profile_for_every_expert_from_calibration_traces(tmp_path: Path) -> None:
    store = write_synthetic_traces(tmp_path / "traces", CATALOGUE_FILE)
    catalogue = load_expert_catalogue(CATALOGUE_FILE)

    profiles = build_skill_profiles(store, catalogue)

    assert set(profiles) == {"general", "math", "code", "medical"}
    calibration = sorted(q.question_id for q in store.load_questions() if q.split == "calibration")
    assert all(p.question_ids == calibration for p in profiles.values())
    written = write_skill_profiles(profiles, tmp_path / "skills")
    assert len(written) == 4
    assert read_skill_profiles(tmp_path / "skills") == profiles
    assert read_skill_profiles(tmp_path / "none") == {}


async def test_coordinator_publishes_profiles_under_skills_keys(tmp_path: Path) -> None:
    store = write_synthetic_traces(tmp_path / "traces", CATALOGUE_FILE)
    catalogue = load_expert_catalogue(CATALOGUE_FILE)
    profiles = build_skill_profiles(store, catalogue)
    registry = InMemoryRegistry(FakeClock())
    fit_checker = FitChecker(14.0, 6.0)
    coordinator = CoordinatorService(
        node_id=NodeId("c"),
        address="http://c:8100",
        policy=GapFillingPolicy(catalogue, fit_checker),
        repair_planner=RepairPlanner(catalogue, fit_checker),
        missing_type_finder=MissingTypeFinder(catalogue, fit_checker),
        demand_tracker=DemandTracker(registry),
        registry=registry,
        transport=None,  # type: ignore[arg-type]
        skill_profiles=profiles,
    )

    await coordinator.publish_skill_profiles()

    entry = (await registry.get("skills/math"))["current"]
    assert entry["expert_type_id"] == "math"

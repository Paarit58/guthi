"""guthi skills build: skill profiles from the traces, written to catalogue/skills/."""

from pathlib import Path
from typing import Annotated

import typer

from guthi.config.settings_loader import load_evaluation_settings, load_expert_catalogue
from guthi.domain.models.skill_profile import compute_coverage
from guthi.evaluation.skill_profile_builder import build_skill_profiles, write_skill_profiles
from guthi.evaluation.trace_store import TraceStore

skills_app = typer.Typer(name="skills", help="Skill profiles (research layer).")


@skills_app.command(name="build")
def build_profiles(
    config: Annotated[Path, typer.Option("--config", help="Evaluation settings YAML.")] = Path(
        "configs/evaluation.yaml"
    ),
) -> None:
    """Build one profile per expert type from the calibration traces."""
    settings = load_evaluation_settings(config)
    catalogue = load_expert_catalogue(settings.catalogue_file)
    profiles = build_skill_profiles(TraceStore(settings.traces_directory), catalogue)
    if not profiles or not next(iter(profiles.values())).question_ids:
        raise typer.BadParameter("no calibration traces yet; run `guthi evaluate traces` first")
    for path in write_skill_profiles(profiles, settings.catalogue_file.parent / "skills"):
        typer.echo(str(path))
    for expert_type_id, profile in profiles.items():
        typer.echo(f"{expert_type_id}: accuracy {profile.compute_accuracy():.1%}")
    typer.echo(f"coverage of all types: {compute_coverage(list(profiles.values())):.1%}")
    routing_profile = TraceStore(settings.traces_directory).load_routing_profile()
    if routing_profile is not None:  # accuracy routing (D69): ship it with the catalogue
        routing_file = settings.catalogue_file.parent / "routing" / "profile.json"
        routing_file.parent.mkdir(parents=True, exist_ok=True)
        routing_file.write_text(routing_profile.model_dump_json(indent=1), encoding="utf-8")
        cluster_count, model_count = len(routing_profile.clusters), len(routing_profile.models)
        typer.echo(f"{routing_file}: {cluster_count} clusters, {model_count} models")

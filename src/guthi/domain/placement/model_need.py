"""How much the accuracy router needs each model, computed from the routing profile."""

from dataclasses import dataclass

from guthi.domain.models.routing_profile import RoutingProfile
from guthi.domain.routing.accuracy_router import AccuracyRouter


@dataclass(frozen=True)
class ModelNeed:
    """share_by_model: the share of questions whose team contains the model (a team of 2
    makes the shares add up to 2: expected calls per question). backup_models: the models
    in no team, most accurate overall first. Team-coverage placement decides from this."""

    share_by_model: dict[str, float]
    backup_models: list[str]
    overall_accuracy_by_model: dict[str, float]

    def list_needed_models(self) -> list[str]:
        """Return the models in some team, most needed first (ties: more accurate first)."""
        return sorted(
            self.share_by_model,
            key=lambda model: (-self.share_by_model[model], -self._accuracy_or_zero(model)),
        )

    def find_accuracy(self, ollama_model: str) -> float | None:
        """Return the model's overall calibration accuracy, or None if it was not profiled."""
        return self.overall_accuracy_by_model.get(ollama_model)

    def _accuracy_or_zero(self, ollama_model: str) -> float:
        return self.overall_accuracy_by_model.get(ollama_model, 0.0)


def compute_model_need(profile: RoutingProfile, team_size: int) -> ModelNeed:
    """Add each cluster's share of calibration questions to every model in its team (the
    top team_size models there, ranked exactly as the router ranks them)."""
    router = AccuracyRouter(profile)
    total_questions = sum(cluster.question_count for cluster in profile.clusters)
    share_by_model: dict[str, float] = {}
    for index, cluster in enumerate(profile.clusters):
        if total_questions == 0 or cluster.question_count == 0:
            continue
        share = cluster.question_count / total_questions
        for ranked in router.rank_models_for_cluster(index)[:team_size]:
            share_by_model[ranked.ollama_model] = (
                share_by_model.get(ranked.ollama_model, 0.0) + share
            )
    backups = sorted(
        (model for model in profile.models if model not in share_by_model),
        key=lambda model: -profile.overall_accuracy_by_model.get(model, 0.0),
    )
    return ModelNeed(
        share_by_model=share_by_model,
        backup_models=backups,
        overall_accuracy_by_model=dict(profile.overall_accuracy_by_model),
    )

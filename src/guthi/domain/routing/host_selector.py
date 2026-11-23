"""Choose the fastest reachable host for each selected expert type, and a combiner host."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from guthi.domain.catalogue.expert_catalogue import GENERAL_EXPERT_TYPE_ID
from guthi.domain.errors import NoHostAvailableError
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.identifiers import ExpertTypeId, NodeId
from guthi.domain.routing.expert_selector import MIN_EXPERT_TYPES
from guthi.domain.routing.latency_estimator import LatencyEstimator


@dataclass(frozen=True)
class HostChoice:
    """The host chosen for one expert type and its estimated answer time."""

    expert_type_id: ExpertTypeId
    node_id: NodeId
    address: str
    estimated_latency_s: float
    ollama_model: str = ""  # set when the host was chosen for a specific model


class HostSelector:
    """Picks, for each expert type, the host expected to answer soonest."""

    def __init__(
        self,
        latency_estimator: LatencyEstimator,
        general_expert_type_id: ExpertTypeId = GENERAL_EXPERT_TYPE_ID,
        min_expert_types: int = MIN_EXPERT_TYPES,
    ) -> None:
        self._latency_estimator = latency_estimator
        self._min_expert_types = min_expert_types
        self._general_expert_type_id = general_expert_type_id

    def select_hosts(
        self,
        selected_expert_type_ids: Sequence[ExpertTypeId],
        scores: Mapping[ExpertTypeId, float],
        announcements: Sequence[ExpertAnnouncement],
        network_delays_s: Mapping[NodeId, float],
        avg_answer_tokens: Mapping[ExpertTypeId, int],
        time_budget_s: float,
        excluded_node_ids: Collection[NodeId],
    ) -> list[HostChoice]:
        """Return one host per expert type that can answer within the time budget.

        Selected types with no host in budget are dropped. If fewer than 2 remain, the next
        best-scoring type with a host is added (general first). Raises NoHostAvailableError
        when no type can be reached at all.
        """
        choices: list[HostChoice] = []
        for expert_type_id in selected_expert_type_ids:
            choice = self._find_fastest_host(
                expert_type_id,
                announcements,
                network_delays_s,
                avg_answer_tokens,
                time_budget_s,
                excluded_node_ids,
            )
            if choice is not None:
                choices.append(choice)

        replacements = [self._general_expert_type_id] + sorted(
            scores, key=lambda expert_type_id: -scores[expert_type_id]
        )
        for expert_type_id in replacements:
            if len(choices) >= self._min_expert_types:
                break
            if any(choice.expert_type_id == expert_type_id for choice in choices):
                continue
            if expert_type_id in selected_expert_type_ids:
                continue  # already tried and unreachable
            choice = self._find_fastest_host(
                expert_type_id,
                announcements,
                network_delays_s,
                avg_answer_tokens,
                time_budget_s,
                excluded_node_ids,
            )
            if choice is not None:
                choices.append(choice)

        if not choices:
            raise NoHostAvailableError("no expert can answer within the time budget")
        return choices

    def select_host_for_type(
        self,
        expert_type_id: ExpertTypeId,
        announcements: Sequence[ExpertAnnouncement],
        network_delays_s: Mapping[NodeId, float],
        avg_answer_tokens: Mapping[ExpertTypeId, int],
        time_budget_s: float,
        excluded_node_ids: Collection[NodeId],
    ) -> HostChoice | None:
        """Return the fastest host of one type within the budget, or None (used for retries)."""
        return self._find_fastest_host(
            expert_type_id,
            announcements,
            network_delays_s,
            avg_answer_tokens,
            time_budget_s,
            excluded_node_ids,
        )

    def select_hosts_for_models(
        self,
        ranked_models: Sequence[str],
        team_size: int,
        announcements: Sequence[ExpertAnnouncement],
        network_delays_s: Mapping[NodeId, float],
        avg_answer_tokens: Mapping[ExpertTypeId, int],
        time_budget_s: float,
        excluded_node_ids: Collection[NodeId],
    ) -> list[HostChoice]:
        """Accuracy routing: the fastest host for each model, best model first, until the team
        has team_size members; a model with no host in budget is skipped for the next best.

        Raises NoHostAvailableError when no ranked model can be reached at all.
        """
        choices: list[HostChoice] = []
        for ollama_model in ranked_models:
            if len(choices) >= team_size:
                break
            best: HostChoice | None = None
            for announcement in announcements:
                if announcement.ollama_model != ollama_model:
                    continue
                if announcement.node_id in excluded_node_ids:
                    continue
                answer_tokens = avg_answer_tokens.get(announcement.expert_type_id)
                if answer_tokens is None:
                    continue
                estimate_s = self._latency_estimator.estimate_latency_s(
                    network_delay_s=network_delays_s.get(announcement.node_id, 0.0),
                    queue_length=announcement.queue_length,
                    avg_answer_tokens=answer_tokens,
                    tokens_per_s=announcement.tokens_per_s,
                )
                if estimate_s > time_budget_s:
                    continue
                if best is None or estimate_s < best.estimated_latency_s:
                    best = HostChoice(
                        expert_type_id=announcement.expert_type_id,
                        node_id=announcement.node_id,
                        address=announcement.address,
                        estimated_latency_s=estimate_s,
                        ollama_model=ollama_model,
                    )
            if best is not None:
                choices.append(best)
        if not choices:
            raise NoHostAvailableError("no ranked model can answer within the time budget")
        return choices

    def select_combiner_host(
        self,
        announcements: Sequence[ExpertAnnouncement],
        network_delays_s: Mapping[NodeId, float],
        combiner_type_ids: Sequence[ExpertTypeId],
        avg_answer_tokens: Mapping[ExpertTypeId, int],
        time_budget_s: float,
        excluded_node_ids: Collection[NodeId],
    ) -> HostChoice | None:
        """Return the nearest, least busy combiner that fits the reserve, or None."""
        candidates = [
            choice
            for expert_type_id in combiner_type_ids
            if (
                choice := self._find_fastest_host(
                    expert_type_id,
                    announcements,
                    network_delays_s,
                    avg_answer_tokens,
                    time_budget_s,
                    excluded_node_ids,
                )
            )
            is not None
        ]
        return min(candidates, key=lambda choice: choice.estimated_latency_s, default=None)

    def _find_fastest_host(
        self,
        expert_type_id: ExpertTypeId,
        announcements: Sequence[ExpertAnnouncement],
        network_delays_s: Mapping[NodeId, float],
        avg_answer_tokens: Mapping[ExpertTypeId, int],
        time_budget_s: float,
        excluded_node_ids: Collection[NodeId],
    ) -> HostChoice | None:
        """The host of one type with the lowest estimate within budget, or None."""
        answer_tokens = avg_answer_tokens.get(expert_type_id)
        if answer_tokens is None:
            return None
        best: HostChoice | None = None
        for announcement in announcements:
            if announcement.expert_type_id != expert_type_id:
                continue
            if announcement.node_id in excluded_node_ids:
                continue
            estimate_s = self._latency_estimator.estimate_latency_s(
                network_delay_s=network_delays_s.get(announcement.node_id, 0.0),
                queue_length=announcement.queue_length,
                avg_answer_tokens=answer_tokens,
                tokens_per_s=announcement.tokens_per_s,
            )
            if estimate_s > time_budget_s:
                continue
            if best is None or estimate_s < best.estimated_latency_s:
                best = HostChoice(
                    expert_type_id=expert_type_id,
                    node_id=announcement.node_id,
                    address=announcement.address,
                    estimated_latency_s=estimate_s,
                )
        return best

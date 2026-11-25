"""Composition root of the simulator: hundreds of peers in SimPy virtual time.

Reuses the domain logic unchanged (matching scores, selection, host choice, agreement,
combine decision, placement, repair, missing types) and the real InMemoryRegistry with the
same expiry rules. Only time, the network and the models are simulated: delays come from
the region table, answers and compute times from the step 8 traces.
"""

import json
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import simpy
import yaml

from guthi.adapters.clock.simulated_clock import SimulatedClock
from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.config.scenario_settings import ScenarioSettings
from guthi.config.settings_loader import (
    load_expert_catalogue,
    load_hardware_classes,
    load_region_delays,
    load_scenario_settings,
)
from guthi.domain.combining.agreement_checker import AgreementChecker
from guthi.domain.combining.answer_extractor import AnswerExtractor
from guthi.domain.combining.combine_decision import NO_EXPERT_TEXT, CombineDecider
from guthi.domain.errors import NoHostAvailableError
from guthi.domain.models.answer import AnswerMethod, ExpertAnswer
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.models.node_profile import HardwareProfile, NodeProfile, Role
from guthi.domain.models.placement_plan import Assignment
from guthi.domain.models.trace_record import TraceRecord
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.missing_type_finder import MissingTypeFinder
from guthi.domain.placement.policy_factory import MODEL_AWARE_POLICIES, create_placement_policy
from guthi.domain.placement.repair_planner import RepairPlanner
from guthi.domain.registry_keys import (
    CLIENT_CACHE_REFRESH_S,
    EXPERT_ANNOUNCEMENT_REFRESH_S,
    EXPERT_ANNOUNCEMENT_TTL_S,
    NODE_PROFILE_REFRESH_S,
    NODE_PROFILE_TTL_S,
    NODES_KEY,
    build_experts_key,
)
from guthi.domain.routing.accuracy_router import AccuracyRouter
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule
from guthi.domain.routing.host_selector import HostChoice, HostSelector
from guthi.domain.routing.latency_estimator import LatencyEstimator
from guthi.emulation.churn_controller import ChurnAction, ChurnController
from guthi.evaluation.metrics import compute_metrics, summarise_seeds
from guthi.evaluation.skill_profile_builder import read_skill_profiles
from guthi.evaluation.trace_store import TraceStore
from guthi.services.client.latency_tracker import LatencyTracker
from guthi.services.node.role_resolver import RoleResolver
from guthi.simulation.coroutine_runner import run_without_waiting
from guthi.simulation.simulated_coordinator import SimulatedCoordinator
from guthi.simulation.simulated_peer import SimulatedPeer
from guthi.simulation.trace_replayer import TraceReplayer
from guthi.simulation.workload_generator import Arrival, WorkloadGenerator

MAX_ATTEMPTS_PER_TYPE = 2  # as the real client (decisions D31)
MILLISECONDS_PER_SECOND = 1000.0
DRAIN_S = 60.0  # let questions asked near the end finish

_ExpertResult = tuple[ExpertAnswer, TraceRecord]


class SimulationEngine:
    """One scenario, one seed."""

    def __init__(self, scenario: ScenarioSettings) -> None:
        self._scenario = scenario
        self._environment = simpy.Environment()
        self._clock = SimulatedClock(self._environment)
        self._registry = InMemoryRegistry(self._clock)
        self._generator = np.random.default_rng(scenario.seed)
        self._catalogue = load_expert_catalogue(scenario.catalogue_file)
        routing = scenario.routing
        self._deadline_s = routing.deadline_s
        self._reserve_s = min(routing.combiner_reserve_s, routing.deadline_s / 2)
        self._delays_ms = {
            key: value * scenario.network.delay_multiplier
            for key, value in load_region_delays(scenario.regions_file).items()
        }
        store = TraceStore(scenario.traces_directory)
        self._replayer = TraceReplayer(store, self._catalogue)
        self._fit_checker = FitChecker(
            routing.deadline_s - routing.combiner_reserve_s, routing.combiner_reserve_s
        )
        self._selector = ExpertSelector(
            SelectionRule(routing.selection_rule),
            selection_ratio=routing.selection_ratio,
            selection_gap=routing.selection_gap,
            max_expert_types=routing.max_expert_types,
            min_expert_types=routing.min_expert_types,
        )
        self._host_selector = HostSelector(
            LatencyEstimator(), min_expert_types=routing.min_expert_types
        )
        self._agreement = AgreementChecker(AnswerExtractor(), routing.agreement_similarity)
        self._decider = CombineDecider()
        self._avg_answer_tokens = {
            t.expert_type_id: t.avg_answer_tokens for t in self._catalogue.list_expert_types()
        }
        self._combiner_type_ids = [t.expert_type_id for t in self._catalogue.list_combiners()]
        # The routing profile feeds accuracy routing (D69) and team-coverage placement (D74).
        routing_profile = None
        if routing.method == "accuracy" or scenario.placement.policy == "team_coverage":
            routing_profile = store.load_routing_profile()
            if routing_profile is None:
                raise ValueError(
                    f"accuracy routing and team_coverage placement need "
                    f"{store.directory}/routing_profile.json"
                )
        self._coordinator = SimulatedCoordinator(
            create_placement_policy(
                scenario.placement.policy,
                self._catalogue,
                self._fit_checker,
                np.random.default_rng(scenario.seed + 3),
                scenario.placement.combiners_required,
                routing_profile=routing_profile,
                team_size=routing.team_size,
                combiner_calls_per_question=scenario.placement.combiner_calls_per_question,
            ),
            RepairPlanner(
                self._catalogue,
                self._fit_checker,
                is_model_aware=scenario.placement.policy in MODEL_AWARE_POLICIES,
            ),
            MissingTypeFinder(self._catalogue, self._fit_checker),
            self._registry,
            self._delays_ms,
            self._send_assignment,
            read_skill_profiles(scenario.catalogue_file.parent / "skills") or None,
        )
        self._peers = self._create_peers()
        self._trackers: dict[str, LatencyTracker] = {}
        self._announcements: list[ExpertAnnouncement] = []
        questions = [q for q in store.load_questions() if q.split == "test"]
        scores: dict[str, dict[ExpertTypeId, float]] = {}
        for row in store.load_matching_scores():
            scores.setdefault(str(row["question_id"]), {})[
                ExpertTypeId(str(row["expert_type_id"]))
            ] = float(row["score"])
        # Accuracy routing (D69): the profile and each question's cluster from the traces.
        self._accuracy_router: AccuracyRouter | None = None
        self._question_clusters: dict[str, int | None] = {}
        self._type_of_model = {
            v.ollama_model: t.expert_type_id
            for t in self._catalogue.list_experts()
            for v in t.variants
        }
        if scenario.routing.method == "accuracy" and routing_profile is not None:
            self._accuracy_router = AccuracyRouter(routing_profile)
            self._question_clusters = store.load_question_clusters()
        self._arrivals = WorkloadGenerator(
            questions,
            scores,
            dict(scenario.workload.region_mix),
            scenario.workload.rate_per_s,
            np.random.default_rng(scenario.seed + 1),
        ).list_arrivals(scenario.duration_s)
        self.rows: list[dict[str, Any]] = []
        self.missing_trace_count = 0

    # ---------------------------------------------------------------- setup

    def _create_peers(self) -> dict[str, SimulatedPeer]:
        scenario = self._scenario
        classes = load_hardware_classes(scenario.hardware_classes_file)
        resolver = RoleResolver(self._catalogue, self._fit_checker)
        divisor = 1.0
        if scenario.speed_reference == "fastest_class":  # match emulation (decisions D36, D55)
            divisor = min(classes.classes[g.hardware].speed_factor for g in scenario.nodes)
        peers: dict[str, SimulatedPeer] = {}
        for group in sorted(scenario.nodes, key=lambda g: not g.coordinator):
            hardware_class = classes.classes[group.hardware]
            speed_factor = hardware_class.speed_factor / divisor
            for _ in range(group.count):
                name = f"p{len(peers):04d}-{group.region_id}"
                hardware = HardwareProfile(
                    os_name="linux",
                    ram_gb=hardware_class.model_memory_gb * 2,
                    accelerator=hardware_class.accelerator,
                    model_memory_gb=hardware_class.model_memory_gb,
                    # Absolute speed: traces were recorded on the reference class (factor 1).
                    tokens_per_s=classes.reference_tokens_per_s / speed_factor,
                    benchmark_model_memory_gb=classes.reference_model_memory_gb,
                )
                draft = NodeProfile(
                    node_id=NodeId(name),
                    address=f"http://{name}",
                    region_id=RegionId(group.region_id),
                    roles=frozenset({Role.CLIENT}),
                    share=True,
                    hardware=hardware,
                )
                roles = resolver.resolve_roles("auto", draft, group.coordinator)
                peers[name] = SimulatedPeer(
                    profile=draft.model_copy(update={"roles": roles}),
                    speed_factor=speed_factor,
                    is_churning=group.churn and not group.coordinator and scenario.churn.is_enabled,
                )
        return peers

    # ---------------------------------------------------------------- run

    def run(self) -> list[dict[str, Any]]:
        """Simulate the scenario and return one row per question."""
        environment = self._environment
        for peer in self._peers.values():
            self._bring_online(peer)
        environment.process(self._run_heartbeats())
        environment.process(self._run_membership_checks())
        environment.process(self._run_cache_refresh())
        environment.process(self._run_churn())
        for arrival in self._arrivals:
            environment.process(self._ask_at(arrival))
        environment.run(until=self._scenario.duration_s + DRAIN_S)
        return self.rows

    def _bring_online(self, peer: SimulatedPeer) -> None:
        peer.is_online = True
        self._post_profile(peer)
        if Role.HOST in peer.profile.roles:
            assignment = self._coordinator.handle_join(peer.profile, self._clock.now_s())
            if assignment is not None:
                self._environment.process(
                    self._deliver(peer, assignment, self._scenario.model_load_s)
                )

    def _send_assignment(self, assignment: Assignment) -> None:
        peer = self._peers[assignment.node_id]
        delay_s = self._one_way_s(self._coordinator_region(), peer.profile.region_id)
        self._environment.process(
            self._deliver(peer, assignment, delay_s + self._scenario.model_load_s)
        )

    def _deliver(
        self, peer: SimulatedPeer, assignment: Assignment, after_s: float
    ) -> Generator[Any, Any, None]:
        """The model finishes loading after_s from now; then the host serves and announces."""
        epoch = peer.epoch
        yield self._environment.timeout(after_s)
        if peer.epoch == epoch and peer.is_online:
            peer.load(self._environment, assignment, self._catalogue)
            self._post_announcement(peer)

    def _run_churn(self) -> Generator[Any, Any, None]:
        scenario = self._scenario
        controller = ChurnController(
            np.random.default_rng(scenario.seed + 2),
            scenario.churn.mean_online_s,
            scenario.churn.mean_offline_s,
        )
        events = controller.plan_events(
            [p.name for p in self._peers.values() if p.is_churning], scenario.duration_s
        )
        for event in events:
            yield self._environment.timeout(max(event.at_s - self._clock.now_s(), 0.0))
            peer = self._peers[event.node_name]
            if event.action is ChurnAction.STOP:
                peer.go_offline()
            else:
                self._bring_online(peer)

    def _run_heartbeats(self) -> Generator[Any, Any, None]:
        beat = 0
        while True:
            for peer in self._peers.values():
                if peer.is_online:
                    self._post_announcement(peer)
                    if beat % round(NODE_PROFILE_REFRESH_S / EXPERT_ANNOUNCEMENT_REFRESH_S) == 0:
                        self._post_profile(peer)
            beat += 1
            yield self._environment.timeout(EXPERT_ANNOUNCEMENT_REFRESH_S)

    def _run_membership_checks(self) -> Generator[Any, Any, None]:
        while True:
            yield self._environment.timeout(NODE_PROFILE_REFRESH_S)
            self._coordinator.check_membership(self._clock.now_s())

    def _run_cache_refresh(self) -> Generator[Any, Any, None]:
        while True:
            announcements = []
            for expert_type in self._catalogue.list_expert_types():
                entries = run_without_waiting(
                    self._registry.get(build_experts_key(expert_type.expert_type_id))
                )
                announcements += [
                    ExpertAnnouncement.model_construct(**value) for value in entries.values()
                ]
            self._announcements = announcements
            yield self._environment.timeout(CLIENT_CACHE_REFRESH_S)

    def _post_profile(self, peer: SimulatedPeer) -> None:
        run_without_waiting(
            self._registry.put(NODES_KEY, peer.name, {"node_id": peer.name}, NODE_PROFILE_TTL_S)
        )

    def _post_announcement(self, peer: SimulatedPeer) -> None:
        announcement = peer.build_announcement(self._coordinator.plan.version)
        if announcement is not None:
            run_without_waiting(
                self._registry.put(
                    build_experts_key(announcement.expert_type_id),
                    peer.name,
                    announcement.model_dump(),
                    EXPERT_ANNOUNCEMENT_TTL_S,
                )
            )

    # ---------------------------------------------------------------- one question

    def _ask_at(self, arrival: Arrival) -> Generator[Any, Any, None]:
        yield self._environment.timeout(arrival.at_s)
        yield from self._ask(arrival)

    def _ask(self, arrival: Arrival) -> Generator[Any, Any, None]:
        environment, question = self._environment, arrival.question
        clients = [
            p
            for p in self._peers.values()
            if p.is_online and p.profile.region_id == arrival.region_id
        ]
        row: dict[str, Any] = {
            "benchmark_question_id": question.question_id,
            "question_set": question.question_set,
            "region_id": arrival.region_id,
            "sent_at_s": round(arrival.at_s, 3),
        }
        if not clients:
            self.rows.append(row | {"status": "skipped"})
            return
        client = clients[int(self._generator.integers(len(clients)))]
        tracker = self._trackers.setdefault(
            client.name, LatencyTracker(self._clock, self._scenario.routing.penalty_box_s)
        )
        started_s = environment.now
        expert_end_s = started_s + self._deadline_s - self._reserve_s
        final_end_s = started_s + self._deadline_s
        scores = arrival.scores
        ideal_models: list[str] = []
        if self._accuracy_router is not None:  # Avengers-style routing (D69)
            cluster = self._question_clusters.get(str(question.question_id))
            ideal = self._accuracy_router.rank_models_for_cluster(cluster)
            ideal_models = [r.ollama_model for r in ideal[: self._scenario.routing.team_size]]
            available = {a.ollama_model for a in self._announcements}
            ranked = [r for r in ideal if r.ollama_model in available]
            selected = list(
                dict.fromkeys(
                    self._type_of_model.get(m, ExpertTypeId("general")) for m in ideal_models
                )
            )
        else:
            selected = self._selector.select_expert_types(arrival.scores)
        self._coordinator.record_demand(started_s, arrival.region_id, selected)
        try:
            if self._accuracy_router is not None:
                choices = self._host_selector.select_hosts_for_models(
                    ranked_models=[r.ollama_model for r in ranked],
                    team_size=self._scenario.routing.team_size,
                    announcements=self._announcements,
                    network_delays_s=self._delays_for(client),
                    avg_answer_tokens=self._avg_answer_tokens,
                    time_budget_s=expert_end_s - environment.now,
                    excluded_node_ids=tracker.list_penalised_node_ids(),
                )
                accuracy = {r.ollama_model: r.accuracy for r in ranked}
                scores = {}
                for choice in choices:
                    value = accuracy.get(choice.ollama_model, 0.0)
                    scores[choice.expert_type_id] = max(
                        scores.get(choice.expert_type_id, 0.0), value
                    )
            else:
                choices = self._host_selector.select_hosts(
                    selected_expert_type_ids=selected,
                    scores=arrival.scores,
                    announcements=self._announcements,
                    network_delays_s=self._delays_for(client),
                    avg_answer_tokens=self._avg_answer_tokens,
                    time_budget_s=expert_end_s - environment.now,
                    excluded_node_ids=tracker.list_penalised_node_ids(),
                )
        except NoHostAvailableError:
            self.rows.append(
                row
                | self._finish(
                    started_s, AnswerMethod.TIMEOUT, NO_EXPERT_TEXT, False, [], [], 0, "none", True
                )
            )
            return
        if self._accuracy_router is not None:  # missing: an ideal model had no host in time
            has_missing_type = not set(ideal_models) <= {c.ollama_model for c in choices}
        else:
            has_missing_type = not set(selected) <= {c.expert_type_id for c in choices}
        processes = [
            environment.process(self._call_with_retry(client, tracker, question, c, expert_end_s))
            for c in choices
        ]
        yield environment.all_of(processes) | environment.timeout(
            max(expert_end_s - environment.now, 0.0)
        )
        results: list[_ExpertResult] = [
            p.value for p in processes if p.triggered and p.ok and p.value is not None
        ]
        asked = [c.expert_type_id for c in choices]
        answered = [answer.expert_type_id for answer, _ in results]
        tokens = sum(record.output_tokens for _, record in results)
        texts = [answer.text for answer, _ in results]
        is_agreed = (
            len(results) > 1
            and not self._agreement.should_compare_embeddings(texts)
            and self._agreement.are_in_agreement(texts)
        )
        decision = self._decider.decide([answer for answer, _ in results], scores, is_agreed)
        record_of = {id(answer): record for answer, record in results}
        source = "none"
        if decision.should_call_combiner:
            combined = yield from self._ask_combiner(
                client, tracker, question, results, final_end_s
            )
            if combined is None:
                decision = self._decider.decide_after_combiner_failure(decision)
            else:
                is_correct, source, combiner_tokens = combined
                self.rows.append(
                    row
                    | self._finish(
                        started_s,
                        AnswerMethod.COMBINED,
                        "",
                        is_correct,
                        asked,
                        answered,
                        tokens + combiner_tokens,
                        source,
                        has_missing_type,
                    )
                )
                return
        chosen = decision.chosen_answer
        is_correct = bool(chosen is not None and record_of[id(chosen)].is_correct)
        self.rows.append(
            row
            | self._finish(
                started_s,
                decision.method,
                decision.text,
                is_correct,
                asked,
                answered,
                tokens,
                source,
                has_missing_type,
            )
        )

    def _call_with_retry(
        self,
        client: SimulatedPeer,
        tracker: LatencyTracker,
        question: Any,
        first: HostChoice,
        end_s: float,
    ) -> Generator[Any, Any, _ExpertResult | None]:
        choice: HostChoice | None = first
        attempted: set[NodeId] = set()
        for _ in range(MAX_ATTEMPTS_PER_TYPE):
            assert choice is not None
            attempted.add(choice.node_id)
            result = yield from self._call_expert(client, question, choice, end_s)
            if result is not None:
                return result
            tracker.record_failure(choice.node_id)
            choice = self._host_selector.select_host_for_type(
                expert_type_id=first.expert_type_id,
                announcements=self._announcements,
                network_delays_s=self._delays_for(client),
                avg_answer_tokens=self._avg_answer_tokens,
                time_budget_s=end_s - self._environment.now,
                excluded_node_ids=tracker.list_penalised_node_ids() | attempted,
            )
            if choice is None:
                return None
        return None

    def _call_expert(
        self, client: SimulatedPeer, question: Any, choice: HostChoice, end_s: float
    ) -> Generator[Any, Any, _ExpertResult | None]:
        environment = self._environment
        host = self._peers[choice.node_id]
        one_way_s = self._one_way_s(client.profile.region_id, host.profile.region_id)
        sent_s = environment.now
        yield environment.timeout(one_way_s)
        record = None
        if host.is_online and host.assignment is not None:
            record = self._replayer.find_expert_answer(
                host.assignment.ollama_model, question.question_id
            )
            if record is None:
                self.missing_trace_count += 1
        is_served = False
        if record is not None:
            is_served = yield from host.serve(
                environment,
                choice.expert_type_id,
                end_s - environment.now,
                record.compute_s,
                self._avg_answer_tokens[choice.expert_type_id],
            )
        yield environment.timeout(one_way_s)
        if not is_served or record is None:
            return None
        self._trackers[client.name].record_delay(choice.node_id, 2 * one_way_s)
        answer = ExpertAnswer(
            question_id=question.question_id,
            node_id=choice.node_id,
            expert_type_id=choice.expert_type_id,
            text=record.text,
            output_tokens=record.output_tokens,
            latency_s=environment.now - sent_s,
        )
        return answer, record

    def _ask_combiner(
        self,
        client: SimulatedPeer,
        tracker: LatencyTracker,
        question: Any,
        results: list[_ExpertResult],
        end_s: float,
    ) -> Generator[Any, Any, tuple[bool, str, int] | None]:
        """(is_correct, recorded or assumed, output tokens), or None if the combiner failed."""
        environment = self._environment
        choice = self._host_selector.select_combiner_host(
            announcements=self._announcements,
            network_delays_s=self._delays_for(client),
            combiner_type_ids=self._combiner_type_ids,
            avg_answer_tokens=self._avg_answer_tokens,
            time_budget_s=end_s - environment.now,
            excluded_node_ids=tracker.list_penalised_node_ids(),
        )
        if choice is None:
            return None
        host = self._peers[choice.node_id]
        one_way_s = self._one_way_s(client.profile.region_id, host.profile.region_id)
        yield environment.timeout(one_way_s)
        model = host.assignment.ollama_model if host.assignment else ""
        if self._accuracy_router is not None:  # combiner traces are keyed by models (D69)
            recorded = self._replayer.find_combiner_answer_for_models(
                model, question.question_id, tuple(record.ollama_model for _, record in results)
            )
        else:
            team = frozenset(answer.expert_type_id for answer, _ in results)
            recorded = self._replayer.find_combiner_answer(model, question.question_id, team)
        if recorded is not None:
            compute_s, is_correct, source, tokens = (
                recorded.compute_s,
                recorded.is_correct,
                "recorded",
                recorded.output_tokens,
            )
        else:
            # Not recorded: correct if any expert was right, and marked assumed (step 10 rule).
            tokens = self._avg_answer_tokens[choice.expert_type_id]
            compute_s = tokens / max(host.tokens_per_s * host.speed_factor, 1e-6)
            is_correct, source = any(record.is_correct for _, record in results), "assumed"
        is_served = yield from host.serve(
            environment, choice.expert_type_id, end_s - environment.now, compute_s, tokens
        )
        yield environment.timeout(one_way_s)
        if not is_served or environment.now > end_s:
            tracker.record_failure(choice.node_id)
            return None
        return is_correct, source, tokens

    # ---------------------------------------------------------------- helpers

    def _finish(
        self,
        started_s: float,
        method: AnswerMethod,
        text: str,
        is_correct: bool,
        asked: list[ExpertTypeId],
        answered: list[ExpertTypeId],
        tokens: int,
        source: str,
        has_missing_type: bool,
    ) -> dict[str, Any]:
        return {
            "status": "answered",
            "method": str(method),
            "text": text,
            "is_correct": is_correct,
            "latency_s": self._environment.now - started_s,
            "experts_asked": [str(t) for t in asked],
            "experts_answered": [str(t) for t in answered],
            "output_tokens": tokens,
            "combiner_outcome_source": source,
            "has_missing_type": has_missing_type,
        }

    def _delays_for(self, client: SimulatedPeer) -> dict[NodeId, float]:
        tracker = self._trackers.get(client.name)
        measured = tracker.get_delays_s() if tracker else {}
        return {
            a.node_id: measured.get(
                a.node_id, 2 * self._one_way_s(client.profile.region_id, a.region_id)
            )
            for a in self._announcements
        }

    def _one_way_s(self, from_region: RegionId, to_region: RegionId) -> float:
        round_trip_ms = self._delays_ms.get(
            (from_region, to_region), self._delays_ms.get((to_region, from_region), 0.0)
        )
        return round_trip_ms / 2 / MILLISECONDS_PER_SECOND

    def _coordinator_region(self) -> RegionId:
        return next(
            p.profile.region_id for p in self._peers.values() if Role.COORDINATOR in p.profile.roles
        )

    def summarise(self) -> dict[str, Any]:
        """Metrics of this run, including the honest-combiner numbers."""
        metrics = compute_metrics(self.rows, self._deadline_s)
        answered = [r for r in self.rows if r.get("status") == "answered"]
        combined = [r for r in answered if r["method"] == "combined"]
        assumed = [r for r in combined if r["combiner_outcome_source"] == "assumed"]
        reached_recorded = [
            r
            for r in self.rows
            if r.get("status") != "skipped" and r.get("combiner_outcome_source") != "assumed"
        ]
        metrics |= {
            "combiner_assumed_share": len(assumed) / len(combined) if combined else 0.0,
            "accuracy_without_assumed": (
                sum(bool(r.get("is_correct")) for r in reached_recorded) / len(reached_recorded)
                if reached_recorded
                else None
            ),
            "missing_type_share": (
                sum(bool(r.get("has_missing_type")) for r in answered) / len(answered)
                if answered
                else 0.0
            ),
            "departures_detected": self._coordinator.departures_detected,
            "repairs": self._coordinator.repairs,
            "plan_changes_per_hour": self._coordinator.plan_changes
            / (self._scenario.duration_s / 3600),
            "missing_traces": self.missing_trace_count,
        }
        return metrics


def simulate_scenario(
    scenario_file: Path, output_directory: Path, seed_count: int = 1
) -> dict[str, Any]:
    """Run the scenario once per seed; write results.parquet and metrics.json like experiments."""
    import pandas as pd

    scenario = load_scenario_settings(scenario_file)
    run_directory = output_directory / (time.strftime("%Y%m%d-%H%M%S") + "-" + scenario_file.stem)
    run_directory.mkdir(parents=True, exist_ok=False)
    (run_directory / "scenario.yaml").write_text(scenario_file.read_text("utf-8"), "utf-8")
    rows: list[dict[str, Any]] = []
    per_seed: list[dict[str, Any]] = []
    for offset in range(seed_count):
        seeded = scenario.model_copy(update={"seed": scenario.seed + offset})
        started = time.perf_counter()
        engine = SimulationEngine(seeded)
        rows += [
            row | {"seed": seeded.seed, "experiment": scenario_file.stem} for row in engine.run()
        ]
        per_seed.append(
            {"seed": seeded.seed, "wall_s": round(time.perf_counter() - started, 1)}
            | engine.summarise()
        )
    metrics = {
        "label": scenario_file.stem,
        "mode": "simulate",
        "facts": {
            "deadline_s": scenario.routing.deadline_s,
            "delay_multiplier": scenario.network.delay_multiplier,
            "offline_share": scenario.churn.offline_share,
            "is_single_model": len(load_expert_catalogue(scenario.catalogue_file).list_experts())
            == 1,
            "node_count": sum(group.count for group in scenario.nodes),
            "placement_policy": scenario.placement.policy,
            "min_expert_types": scenario.routing.min_expert_types,
            "catalogue_file": scenario.catalogue_file.as_posix(),
        },
        "per_seed": per_seed,
        "summary": summarise_seeds(per_seed),
    }
    pd.DataFrame(rows).to_parquet(run_directory / "results.parquet", index=False)
    (run_directory / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), "utf-8")
    metrics["run_directory"] = str(run_directory)
    return metrics


def write_scenario_with(scenario_file: Path, changes: dict[str, Any], output_file: Path) -> Path:
    """A copy of a scenario with some top-level fields changed (used for sweeps)."""
    values = yaml.safe_load(scenario_file.read_text("utf-8")) | changes
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(yaml.safe_dump(values, sort_keys=False), "utf-8")
    return output_file

"""The full ask flow on the user's own node: match, select, ask in parallel, combine."""

import asyncio
import uuid
from collections.abc import Mapping

import structlog

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.catalogue.expert_prompt import build_expert_system_prompt
from guthi.domain.combining.agreement_checker import AgreementChecker
from guthi.domain.combining.combine_decision import NO_EXPERT_TEXT, CombineDecider
from guthi.domain.combining.combiner_prompt import build_combiner_prompt
from guthi.domain.errors import GuthiError, NoHostAvailableError
from guthi.domain.models.answer import AnswerMethod, ExpertAnswer, FinalAnswer
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, QuestionId
from guthi.domain.routing.accuracy_router import AccuracyRouter
from guthi.domain.routing.expert_matcher import ExpertMatcher
from guthi.domain.routing.expert_selector import ExpertSelector
from guthi.domain.routing.host_selector import HostChoice, HostSelector
from guthi.observability import event_names
from guthi.ports.clock import Clock
from guthi.ports.embedder import Embedder
from guthi.ports.transport import Transport
from guthi.services.client.demand_recorder import DemandRecorder
from guthi.services.client.latency_tracker import LatencyTracker
from guthi.services.client.registry_cache import RegistryCache

GENERATE_PATH = "/v1/generate"
MAX_ATTEMPTS_PER_TYPE = 2  # the chosen host, then the next-best one if it failed

logger = structlog.get_logger()


class QuestionService:
    """Answers one question within its deadline; the last combiner_reserve_s is for combining."""

    def __init__(
        self,
        catalogue: ExpertCatalogue,
        expert_vectors: Mapping[ExpertTypeId, list[float]],
        embedder: Embedder,
        matcher: ExpertMatcher,
        selector: ExpertSelector,
        host_selector: HostSelector,
        agreement_checker: AgreementChecker,
        decider: CombineDecider,
        registry_cache: RegistryCache,
        latency_tracker: LatencyTracker,
        transport: Transport,
        clock: Clock,
        default_deadline_s: float,
        combiner_reserve_s: float,
        demand_recorder: DemandRecorder | None = None,
        accuracy_router: AccuracyRouter | None = None,
        team_size: int = 2,
    ) -> None:
        # Accuracy routing (D69): when set, the team is the most accurate reachable models.
        self._accuracy_router = accuracy_router
        self._team_size = team_size
        self._demand_recorder = demand_recorder
        self._catalogue = catalogue
        self._expert_vectors = dict(expert_vectors)
        self._embedder = embedder
        self._matcher = matcher
        self._selector = selector
        self._host_selector = host_selector
        self._agreement_checker = agreement_checker
        self._decider = decider
        self._registry_cache = registry_cache
        self._latency_tracker = latency_tracker
        self._transport = transport
        self._clock = clock
        self._default_deadline_s = default_deadline_s
        self._combiner_reserve_s = combiner_reserve_s
        self._avg_answer_tokens = {
            t.expert_type_id: t.avg_answer_tokens for t in catalogue.list_expert_types()
        }

    async def ask(self, text: str, deadline_s: float | None = None) -> FinalAnswer:
        """Return the final answer; never later than the deadline (plus the last network hop)."""
        question_id = QuestionId(uuid.uuid4().hex)
        started_s = self._clock.now_s()
        deadline_s = deadline_s if deadline_s is not None else self._default_deadline_s
        reserve_s = min(self._combiner_reserve_s, deadline_s / 2)
        expert_end_s = started_s + deadline_s - reserve_s
        final_end_s = started_s + deadline_s

        question_vector = (await self._embedder.embed([text]))[0]
        announcements = self._registry_cache.list_announcements()
        try:
            if self._accuracy_router is not None:
                choices, scores = self._choose_by_accuracy(
                    question_vector, announcements, expert_end_s
                )
                if self._demand_recorder is not None:
                    self._demand_recorder.record_question([c.expert_type_id for c in choices])
            else:
                scores = self._matcher.score_expert_types(question_vector, self._expert_vectors)
                selected = self._selector.select_expert_types(scores)
                if self._demand_recorder is not None:
                    self._demand_recorder.record_question(selected)
                choices = self._host_selector.select_hosts(
                    selected_expert_type_ids=selected,
                    scores=scores,
                    announcements=announcements,
                    network_delays_s=self._latency_tracker.get_delays_s(),
                    avg_answer_tokens=self._avg_answer_tokens,
                    time_budget_s=expert_end_s - self._clock.now_s(),
                    excluded_node_ids=self._latency_tracker.list_penalised_node_ids(),
                )
        except NoHostAvailableError:
            return self._finish(
                question_id, NO_EXPERT_TEXT, AnswerMethod.TIMEOUT, [], [], started_s
            )

        answers = await self._ask_experts(question_id, text, choices, expert_end_s)
        asked = [choice.expert_type_id for choice in choices]
        answered = [answer.expert_type_id for answer in answers]

        is_agreed = False
        if len(answers) > 1:
            is_agreed = await self._check_agreement(answers)
        decision = self._decider.decide(answers, scores, is_agreed)
        if not decision.should_call_combiner:
            return self._finish(
                question_id, decision.text, decision.method, asked, answered, started_s
            )

        combined = await self._ask_combiner(question_id, text, answers, final_end_s)
        if combined is None:
            decision = self._decider.decide_after_combiner_failure(decision)
            return self._finish(
                question_id, decision.text, decision.method, asked, answered, started_s
            )
        return self._finish(
            question_id, combined.text, AnswerMethod.COMBINED, asked, answered, started_s
        )

    def _choose_by_accuracy(
        self,
        question_vector: list[float],
        announcements: list[ExpertAnnouncement],
        expert_end_s: float,
    ) -> tuple[list[HostChoice], dict[ExpertTypeId, float]]:
        """The most accurate reachable models for the question's cluster, and a score per
        expert type (its best chosen model's accuracy) for picking the best-matching answer."""
        assert self._accuracy_router is not None
        available = {a.ollama_model for a in announcements}
        ranked = self._accuracy_router.rank_models(question_vector, available)
        choices = self._host_selector.select_hosts_for_models(
            ranked_models=[r.ollama_model for r in ranked],
            team_size=self._team_size,
            announcements=announcements,
            network_delays_s=self._latency_tracker.get_delays_s(),
            avg_answer_tokens=self._avg_answer_tokens,
            time_budget_s=expert_end_s - self._clock.now_s(),
            excluded_node_ids=self._latency_tracker.list_penalised_node_ids(),
        )
        accuracy = {r.ollama_model: r.accuracy for r in ranked}
        scores: dict[ExpertTypeId, float] = {}
        for choice in choices:
            value = accuracy.get(choice.ollama_model, 0.0)
            scores[choice.expert_type_id] = max(scores.get(choice.expert_type_id, 0.0), value)
        return choices, scores

    async def _ask_experts(
        self, question_id: QuestionId, text: str, choices: list[HostChoice], end_s: float
    ) -> list[ExpertAnswer]:
        """Ask every chosen host at once; keep what arrives before the expert time is up."""
        current_node_ids = [[choice.node_id] for choice in choices]  # updated on retry
        tasks = [
            asyncio.create_task(
                self._call_with_retry(
                    question_id,
                    choice,
                    build_expert_system_prompt(
                        self._catalogue.get_expert_type(choice.expert_type_id)
                    ),
                    text,
                    end_s,
                    current_node_ids[index],
                )
            )
            for index, choice in enumerate(choices)
        ]
        done, pending = await asyncio.wait(tasks, timeout=max(end_s - self._clock.now_s(), 0))
        for task in pending:
            task.cancel()
            self._latency_tracker.record_failure(current_node_ids[tasks.index(task)][-1])
        answers_by_task = {task: task.result() for task in done}
        return [answer for task in tasks if (answer := answers_by_task.get(task)) is not None]

    async def _ask_combiner(
        self,
        question_id: QuestionId,
        text: str,
        answers: list[ExpertAnswer],
        end_s: float,
    ) -> ExpertAnswer | None:
        """Ask the nearest, least busy combiner; None if there is none in time or it fails."""
        choice = self._host_selector.select_combiner_host(
            announcements=self._registry_cache.list_announcements(),
            network_delays_s=self._latency_tracker.get_delays_s(),
            combiner_type_ids=[t.expert_type_id for t in self._catalogue.list_combiners()],
            avg_answer_tokens=self._avg_answer_tokens,
            time_budget_s=end_s - self._clock.now_s(),
            excluded_node_ids=self._latency_tracker.list_penalised_node_ids(),
        )
        if choice is None:
            logger.info(event_names.CLIENT_COMBINER_FAILED, question_id=question_id, reason="none")
            return None
        prompt = build_combiner_prompt(text, [(a.expert_type_id, a.text) for a in answers])
        node_ids = [choice.node_id]
        try:
            return await asyncio.wait_for(
                self._call_with_retry(
                    question_id, choice, prompt.system_prompt, prompt.user_prompt, end_s, node_ids
                ),
                timeout=max(end_s - self._clock.now_s(), 0),
            )
        except TimeoutError:
            self._latency_tracker.record_failure(node_ids[-1])
            logger.info(event_names.CLIENT_COMBINER_FAILED, question_id=question_id, reason="late")
            return None

    async def _call_with_retry(
        self,
        question_id: QuestionId,
        first_choice: HostChoice,
        system_prompt: str,
        user_prompt: str,
        end_s: float,
        attempted_node_ids: list[NodeId],
    ) -> ExpertAnswer | None:
        """Call the chosen host; if it fails (for example it just left), try the next-best
        host of the same type once, if one can still answer before end_s."""
        choice: HostChoice | None = first_choice
        for attempt in range(MAX_ATTEMPTS_PER_TYPE):
            assert choice is not None
            if attempt > 0:
                attempted_node_ids.append(choice.node_id)
            answer = await self._call_host(question_id, choice, system_prompt, user_prompt, end_s)
            if answer is not None:
                return answer
            choice = self._host_selector.select_host_for_type(
                expert_type_id=first_choice.expert_type_id,
                announcements=self._registry_cache.list_announcements(),
                network_delays_s=self._latency_tracker.get_delays_s(),
                avg_answer_tokens=self._avg_answer_tokens,
                time_budget_s=end_s - self._clock.now_s(),
                excluded_node_ids=self._latency_tracker.list_penalised_node_ids()
                | set(attempted_node_ids),
            )
            if choice is None:
                return None
            logger.info(
                event_names.CLIENT_EXPERT_RETRIED,
                question_id=question_id,
                expert_type_id=first_choice.expert_type_id,
                target_node_id=choice.node_id,
            )
        return None

    async def _call_host(
        self,
        question_id: QuestionId,
        choice: HostChoice,
        system_prompt: str,
        user_prompt: str,
        end_s: float,
    ) -> ExpertAnswer | None:
        """POST /v1/generate to one host; None (and the penalty box) on any failure."""
        sent_s = self._clock.now_s()
        time_budget_s = max(end_s - sent_s, 0.0)
        body = {
            "question_id": question_id,
            "expert_type_id": choice.expert_type_id,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "time_budget_s": time_budget_s,
        }
        try:
            reply = await self._transport.call(choice.address, GENERATE_PATH, body, time_budget_s)
            answer = ExpertAnswer.model_validate(reply)
        except (GuthiError, ValueError) as error:
            self._latency_tracker.record_failure(choice.node_id)
            logger.info(
                event_names.CLIENT_EXPERT_FAILED,
                question_id=question_id,
                target_node_id=choice.node_id,
                expert_type_id=choice.expert_type_id,
                error=type(error).__name__,
            )
            return None
        round_trip_s = self._clock.now_s() - sent_s
        self._latency_tracker.record_delay(choice.node_id, round_trip_s - answer.latency_s)
        return answer

    async def _check_agreement(self, answers: list[ExpertAnswer]) -> bool:
        texts = [answer.text for answer in answers]
        vectors = (
            await self._embedder.embed(texts)
            if self._agreement_checker.should_compare_embeddings(texts)
            else None
        )
        return self._agreement_checker.are_in_agreement(texts, vectors)

    def _finish(
        self,
        question_id: QuestionId,
        text: str,
        method: AnswerMethod,
        asked: list[ExpertTypeId],
        answered: list[ExpertTypeId],
        started_s: float,
    ) -> FinalAnswer:
        final = FinalAnswer(
            question_id=question_id,
            text=text,
            method=method,
            experts_asked=asked,
            experts_answered=answered,
            latency_s=self._clock.now_s() - started_s,
        )
        logger.info(
            event_names.CLIENT_QUESTION_ANSWERED,
            question_id=question_id,
            method=method,
            experts_asked=asked,
            experts_answered=answered,
            latency_s=round(final.latency_s, 3),
        )
        return final

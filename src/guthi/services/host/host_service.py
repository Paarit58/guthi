"""The host's workflow: load the assigned expert, announce it, answer generate requests."""

import asyncio
from dataclasses import dataclass

import structlog

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.errors import ExpertNotLoadedError
from guthi.domain.models.answer import ExpertAnswer
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, QuestionId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment
from guthi.domain.registry_keys import EXPERT_ANNOUNCEMENT_TTL_S, build_experts_key
from guthi.observability import event_names
from guthi.ports.clock import Clock
from guthi.ports.model_server import GenerateResult, ModelServer
from guthi.ports.registry import Registry
from guthi.services.host.request_queue import RequestQueue

SPEED_SMOOTHING = 0.3  # weight of the newest measurement in the running speed

logger = structlog.get_logger()


@dataclass
class _LoadedExpert:
    assignment: Assignment
    queue: RequestQueue
    tokens_per_s: float


class HostService:
    """Runs one expert at a time; a new assignment loads first, then the old one unloads."""

    def __init__(
        self,
        profile: NodeProfile,
        catalogue: ExpertCatalogue,
        model_server: ModelServer,
        registry: Registry,
        clock: Clock,
        safety_cap_tokens: int,
    ) -> None:
        self._profile = profile
        self._catalogue = catalogue
        self._model_server = model_server
        self._registry = registry
        self._clock = clock
        self._safety_cap_tokens = safety_cap_tokens
        self._worker_count = 1 if profile.hardware.accelerator == "cpu" else 2
        self._loaded: _LoadedExpert | None = None
        self._plan_version = 0
        self._assign_lock = asyncio.Lock()

    @property
    def node_id(self) -> NodeId:
        return self._profile.node_id

    @property
    def plan_version(self) -> int:
        return self._plan_version

    @property
    def assignment(self) -> Assignment | None:
        """The expert this host runs now."""
        return self._loaded.assignment if self._loaded else None

    async def apply_assignment(self, assignment: Assignment, plan_version: int) -> None:
        """Load the new expert, announce it, then unload the previous one (make-before-break)."""
        async with self._assign_lock:
            if plan_version < self._plan_version:
                return  # an older plan arrived late
            previous = self._loaded
            if previous is not None and previous.assignment == assignment:
                self._plan_version = plan_version
                return
            await self._model_server.ensure_loaded(assignment.ollama_model)
            queue = RequestQueue(
                self._worker_count,
                self._clock,
                lambda: self._estimate_answer_s(),
            )
            queue.start()
            self._loaded = _LoadedExpert(
                assignment=assignment,
                queue=queue,
                tokens_per_s=self._estimate_initial_tokens_per_s(assignment),
            )
            self._plan_version = plan_version
            logger.info(
                event_names.HOST_EXPERT_LOADED,
                expert_type_id=assignment.expert_type_id,
                ollama_model=assignment.ollama_model,
                plan_version=plan_version,
            )
            await self.publish_announcement()
            if previous is not None:
                await previous.queue.stop()
                if previous.assignment.ollama_model != assignment.ollama_model:
                    await self._model_server.unload(previous.assignment.ollama_model)
                logger.info(
                    event_names.HOST_EXPERT_UNLOADED,
                    expert_type_id=previous.assignment.expert_type_id,
                )

    async def generate(
        self,
        question_id: QuestionId,
        expert_type_id: ExpertTypeId,
        system_prompt: str,
        user_prompt: str,
        time_budget_s: float,
    ) -> ExpertAnswer:
        """Answer with the loaded expert, or raise ExpertNotLoadedError / DeadlineExceededError."""
        loaded = self._loaded
        if loaded is None or loaded.assignment.expert_type_id != expert_type_id:
            raise ExpertNotLoadedError(f"{self.node_id} does not run {expert_type_id}")
        started_s = self._clock.now_s()

        async def run() -> GenerateResult:
            return await self._model_server.generate(
                loaded.assignment.ollama_model,
                system_prompt,
                user_prompt,
                max_tokens=self._safety_cap_tokens,
            )

        try:
            result: GenerateResult = await loaded.queue.submit(run, time_budget_s)
        except Exception:
            logger.info(
                event_names.HOST_REQUEST_DROPPED,
                question_id=question_id,
                expert_type_id=expert_type_id,
            )
            raise
        self._update_speed(loaded, result)
        latency_s = self._clock.now_s() - started_s
        logger.info(
            event_names.HOST_REQUEST_ANSWERED,
            question_id=question_id,
            expert_type_id=expert_type_id,
            output_tokens=result.output_tokens,
            latency_s=round(latency_s, 3),
        )
        return ExpertAnswer(
            question_id=question_id,
            node_id=self.node_id,
            expert_type_id=expert_type_id,
            text=result.text,
            output_tokens=result.output_tokens,
            latency_s=latency_s,
        )

    def build_announcement(self) -> ExpertAnnouncement | None:
        """The DHT entry for the loaded expert, or None if nothing is loaded."""
        loaded = self._loaded
        if loaded is None:
            return None
        return ExpertAnnouncement(
            node_id=self.node_id,
            address=self._profile.address,
            region_id=self._profile.region_id,
            expert_type_id=loaded.assignment.expert_type_id,
            ollama_model=loaded.assignment.ollama_model,
            queue_length=loaded.queue.queue_length,
            tokens_per_s=max(loaded.tokens_per_s, 1e-6),
            plan_version=self._plan_version,
        )

    async def publish_announcement(self) -> None:
        """Post experts/<type>/<node id>; refreshed every 5 s by the runtime."""
        announcement = self.build_announcement()
        if announcement is None:
            return
        await self._registry.put(
            build_experts_key(announcement.expert_type_id),
            self.node_id,
            announcement.model_dump(mode="json"),
            EXPERT_ANNOUNCEMENT_TTL_S,
        )

    def build_status(self) -> dict[str, object]:
        """Loaded models, queue lengths and plan version (GET /v1/status)."""
        loaded = self._loaded
        queue_lengths = (
            {loaded.assignment.expert_type_id: loaded.queue.queue_length} if loaded else {}
        )
        return {
            "loaded_models": [loaded.assignment.ollama_model] if loaded else [],
            "queue_lengths": queue_lengths,
            "plan_version": self._plan_version,
        }

    async def stop(self) -> None:
        """Stop the queue workers."""
        if self._loaded is not None:
            await self._loaded.queue.stop()

    def _estimate_answer_s(self) -> float:
        loaded = self._loaded
        if loaded is None or loaded.tokens_per_s <= 0:
            return float("inf")
        expert_type = self._catalogue.get_expert_type(loaded.assignment.expert_type_id)
        return expert_type.avg_answer_tokens / loaded.tokens_per_s

    def _estimate_initial_tokens_per_s(self, assignment: Assignment) -> float:
        """Benchmark speed scaled by model size, until the model has really run."""
        expert_type = self._catalogue.get_expert_type(assignment.expert_type_id)
        memory_gb = next(
            (
                v.memory_gb
                for v in expert_type.variants
                if v.ollama_model == assignment.ollama_model
            ),
            expert_type.variants[0].memory_gb,
        )
        hardware = self._profile.hardware
        return hardware.tokens_per_s * hardware.benchmark_model_memory_gb / memory_gb

    @staticmethod
    def _update_speed(loaded: _LoadedExpert, result: GenerateResult) -> None:
        if result.compute_s <= 0 or result.output_tokens <= 0:
            return
        measured = result.output_tokens / result.compute_s
        loaded.tokens_per_s = (1 - SPEED_SMOOTHING) * loaded.tokens_per_s + (
            SPEED_SMOOTHING * measured
        )

"""Composition root of a real node: choose adapters, start roles, loops and the HTTP API."""

import asyncio
import contextlib
import hashlib
import importlib.util
import json
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import structlog
import uvicorn
from fastapi import FastAPI

from guthi.adapters.clock.system_clock import SystemClock
from guthi.adapters.embedder.hashing_embedder import HashingEmbedder
from guthi.adapters.embedder.sentence_transformer_embedder import SentenceTransformerEmbedder
from guthi.adapters.model_server.ollama_model_server import OllamaModelServer
from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.adapters.registry.hivemind_registry import HivemindRegistry
from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.adapters.registry.relay_registry import RelayRegistry
from guthi.adapters.transport.emulated_transport import EmulatedTransport
from guthi.adapters.transport.http_transport import HttpTransport
from guthi.api.app_factory import create_app
from guthi.config.node_settings import NodeSettings
from guthi.config.settings_loader import (
    load_example_questions,
    load_expert_catalogue,
    load_region_delays,
)
from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.combining.agreement_checker import AgreementChecker
from guthi.domain.combining.answer_extractor import AnswerExtractor
from guthi.domain.combining.combine_decision import CombineDecider
from guthi.domain.errors import GuthiError
from guthi.domain.models.identifiers import ExpertTypeId, NodeId, RegionId
from guthi.domain.models.node_profile import NodeProfile, Role
from guthi.domain.models.placement_plan import Assignment
from guthi.domain.models.routing_profile import RoutingProfile
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.missing_type_finder import MissingTypeFinder
from guthi.domain.placement.placement_policy import PlacementPolicy
from guthi.domain.placement.policy_factory import MODEL_AWARE_POLICIES, create_placement_policy
from guthi.domain.placement.repair_planner import RepairPlanner
from guthi.domain.registry_keys import (
    CLIENT_CACHE_REFRESH_S,
    COORDINATOR_KEY,
    COORDINATOR_REFRESH_S,
    CURRENT_SUBKEY,
    NODE_PROFILE_REFRESH_S,
    PLAN_CHECK_S,
    PLAN_KEY,
    PLAN_REFRESH_S,
    SKILLS_REFRESH_S,
    STATS_REFRESH_S,
)
from guthi.domain.routing.accuracy_router import AccuracyRouter
from guthi.domain.routing.expert_matcher import ExpertMatcher
from guthi.domain.routing.expert_selector import ExpertSelector, SelectionRule
from guthi.domain.routing.host_selector import HostSelector
from guthi.domain.routing.latency_estimator import LatencyEstimator
from guthi.emulation.hardware_emulator import HardwareEmulator
from guthi.evaluation.skill_profile_builder import read_skill_profiles
from guthi.observability import event_names
from guthi.ports.clock import Clock
from guthi.ports.embedder import Embedder
from guthi.ports.model_server import GenerateResult, ModelServer
from guthi.ports.registry import Registry
from guthi.ports.transport import Transport
from guthi.services.client.demand_recorder import DemandRecorder
from guthi.services.client.latency_tracker import LatencyTracker
from guthi.services.client.question_service import QuestionService
from guthi.services.client.registry_cache import RegistryCache
from guthi.services.coordinator.coordinator_service import CoordinatorService
from guthi.services.coordinator.demand_tracker import DemandTracker
from guthi.services.coordinator.membership_monitor import MembershipMonitor
from guthi.services.host.heartbeat_publisher import HeartbeatPublisher
from guthi.services.host.host_service import HostService
from guthi.services.host.plan_watcher import PlanWatcher
from guthi.services.node.expert_vector_builder import build_expert_vectors
from guthi.services.node.hardware_profiler import HardwareOverrides, HardwareProfiler
from guthi.services.node.periodic_runner import run_periodically
from guthi.services.node.role_resolver import RoleResolver

DHT_ADDRESSES_FILE_NAME = "dht_addresses.txt"  # this node's DHT multiaddresses, for bootstrap
JOIN_TIMEOUT_S = 30.0
LEAVE_TIMEOUT_S = 3.0
RANDOM_POLICY_SEED = 0  # emulation and simulation pass the scenario seed instead
# Hosts learn their speed from answers, so the default recording must have a realistic
# speed (100 tokens/s), or replay hosts soon look too slow for any budget (decisions D42).
REPLAY_DEFAULT_RESULT = GenerateResult(
    text="This is a recorded answer.", prompt_tokens=50, output_tokens=200, compute_s=2.0
)

logger = structlog.get_logger()


@dataclass
class NodeAdapters:
    """The concrete technology behind each port."""

    model_server: ModelServer
    registry: Registry
    transport: Transport
    embedder: Embedder
    clock: Clock


def create_default_adapters(settings: NodeSettings, http_client: httpx.AsyncClient) -> NodeAdapters:
    """Choose adapters from the settings (a real node)."""
    clock = SystemClock()
    model_server: ModelServer
    if settings.model_server.kind == "ollama":
        model_server = OllamaModelServer(http_client, settings.model_server.url)
    elif settings.model_server.replay_file is not None:
        model_server = ReplayModelServer.from_jsonl(
            settings.model_server.replay_file, clock, default_result=REPLAY_DEFAULT_RESULT
        )
    else:
        model_server = ReplayModelServer({}, clock, default_result=REPLAY_DEFAULT_RESULT)

    registry: Registry
    if settings.registry.kind == "hivemind":
        registry = HivemindRegistry(
            settings.swarm_name,
            settings.dht.listen_addresses,
            addresses_file=settings.data_directory / DHT_ADDRESSES_FILE_NAME,
        )
    elif settings.registry.kind == "relay" and not settings.coordinator:
        if settings.registry.relay_address is None:
            raise ValueError("registry.kind relay needs registry.relay_address")
        registry = RelayRegistry(http_client, settings.registry.relay_address)
    else:  # in_memory, or the relay itself (kept by the coordinator)
        registry = InMemoryRegistry(clock)

    embedder: Embedder
    if settings.embedder.kind == "hashing":
        embedder = HashingEmbedder()
    else:
        if importlib.util.find_spec("sentence_transformers") is None:
            raise ValueError(
                "embedder.kind sentence_transformer needs the embed extra: "
                "uv sync --extra embed (or set embedder.kind: hashing)"
            )
        embedder = SentenceTransformerEmbedder(settings.embedder.model_name)
    transport: Transport = HttpTransport(http_client)
    emulation = settings.emulation
    if emulation is not None:
        model_server = HardwareEmulator(model_server, clock, emulation.speed_factor)
        transport = EmulatedTransport(
            transport,
            clock,
            own_region_id=settings.region_id,
            address_regions=emulation.address_regions,
            round_trip_ms=_load_region_delays(settings),
            generator=np.random.default_rng(emulation.seed),
            jitter_ratio=emulation.jitter_ratio,
            loss_rate=emulation.loss_rate,
        )
    return NodeAdapters(model_server, registry, transport, embedder, clock)


def _load_region_delays(settings: NodeSettings) -> dict[tuple[RegionId, RegionId], float]:
    return load_region_delays(settings.regions_file) if settings.regions_file else {}


class _ServerWithoutSignalHandlers(uvicorn.Server):
    """The CLI handles Ctrl+C itself, so uvicorn must not capture signals."""

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        yield


class NodeRuntime:
    """Startup, background loops and shutdown of one node (technical doc, Node lifecycle)."""

    def __init__(
        self,
        settings: NodeSettings,
        catalogue_file: Path,
        adapters: NodeAdapters | None = None,
    ) -> None:
        self._settings = settings
        self._catalogue_file = catalogue_file
        self._adapters = adapters
        self._http_client: httpx.AsyncClient | None = None
        self._loops: list[asyncio.Task[None]] = []
        self._server: uvicorn.Server | None = None
        self._server_task: asyncio.Task[None] | None = None
        self.address = f"http://{settings.listen_host}:{settings.port}"
        self.app: FastAPI | None = None
        self.profile: NodeProfile | None = None
        self.coordinator_service: CoordinatorService | None = None
        self.host_service: HostService | None = None
        self.question_service: QuestionService | None = None

    async def start(self, should_serve_http: bool = True) -> None:
        """Run the startup sequence; returns once the node serves and has joined."""
        settings = self._settings
        catalogue = load_expert_catalogue(self._catalogue_file)
        if self._adapters is None:
            self._http_client = httpx.AsyncClient()
            self._adapters = create_default_adapters(settings, self._http_client)
        adapters = self._adapters
        node_id = self._resolve_node_id()
        structlog.contextvars.bind_contextvars(node_id=node_id)

        fit_checker = FitChecker(
            expert_time_budget_s=settings.routing.deadline_s - settings.routing.combiner_reserve_s,
            combiner_reserve_s=settings.routing.combiner_reserve_s,
        )
        hardware = await HardwareProfiler(adapters.model_server).profile_hardware(
            benchmark_variant=min(
                (v for t in catalogue.list_experts() for v in t.variants),
                key=lambda variant: variant.memory_gb,
            ),
            should_benchmark=settings.share,
            overrides=HardwareOverrides(
                accelerator=None
                if settings.hardware.accelerator == "auto"
                else settings.hardware.accelerator,
                gpu_memory_gb=settings.hardware.gpu_memory_gb,
                model_memory_gb=settings.hardware.model_memory_gb,
                tokens_per_s=settings.hardware.tokens_per_s,
                benchmark_model_memory_gb=settings.hardware.benchmark_model_memory_gb,
            ),
        )
        logger.info(event_names.NODE_HARDWARE_PROFILED, **hardware.model_dump())
        draft = NodeProfile(
            node_id=node_id,
            address=self.address,
            region_id=settings.region_id,
            roles=frozenset({Role.CLIENT}),
            share=settings.share,
            hardware=hardware,
        )
        roles = RoleResolver(catalogue, fit_checker).resolve_roles(
            settings.roles, draft, settings.coordinator
        )
        self.profile = draft.model_copy(update={"roles": roles})
        logger.info(event_names.NODE_ROLES_RESOLVED, roles=sorted(roles))

        expert_vectors = await self._load_expert_vectors(catalogue, adapters.embedder)
        await adapters.registry.start(list(settings.bootstrap_addresses))
        self._create_services(catalogue, fit_checker, expert_vectors)

        self.app = create_app(
            get_profile=self._get_profile,
            clock=adapters.clock,
            question_service=self.question_service,
            host_service=self.host_service,
            coordinator_service=self.coordinator_service,
            relay_registry=adapters.registry
            if settings.registry.kind == "relay" and settings.coordinator
            else None,
        )
        if should_serve_http:
            await self._start_http_server(self.app)

        heartbeat = HeartbeatPublisher(
            adapters.registry, adapters.clock, self._get_profile, self.host_service
        )
        await heartbeat.publish_node_profile()  # before /v1/join, so the monitor sees it
        self._start_task(heartbeat.run())
        coordinator = self.coordinator_service
        if coordinator is not None:
            await coordinator.publish_coordinator_entry()
            await coordinator.publish_plan()
            monitor = MembershipMonitor(coordinator, adapters.registry, adapters.clock)
            self._start_loop(COORDINATOR_REFRESH_S, coordinator.publish_coordinator_entry)
            self._start_loop(NODE_PROFILE_REFRESH_S, self._discard_result(monitor.check_membership))
            self._start_loop(PLAN_REFRESH_S, coordinator.publish_plan)
            await coordinator.publish_skill_profiles()
            self._start_loop(SKILLS_REFRESH_S, coordinator.publish_skill_profiles)
        if self.host_service is not None:
            await self._join_swarm(self.host_service)
            watcher = PlanWatcher(adapters.registry, self.host_service)
            self._start_loop(PLAN_CHECK_S, watcher.check_plan)
        await self._registry_cache.refresh()
        self._start_loop(CLIENT_CACHE_REFRESH_S, self._registry_cache.refresh)
        self._start_loop(STATS_REFRESH_S, self._demand_recorder.publish_stats)
        logger.info(event_names.NODE_STARTED, address=self.address)

    async def stop(self) -> None:
        """Stop work, say goodbye to the coordinator (best effort), leave the registry."""
        for loop in self._loops:
            loop.cancel()
        for loop in self._loops:
            with contextlib.suppress(asyncio.CancelledError):
                await loop
        self._loops = []
        if self.host_service is not None:
            await self._leave_swarm()
            await self.host_service.stop()
        if self._server is not None and self._server_task is not None:
            self._server.should_exit = True
            with contextlib.suppress(asyncio.CancelledError):
                await self._server_task
        if self._adapters is not None:
            await self._adapters.registry.stop()
        if self._http_client is not None:
            await self._http_client.aclose()
        logger.info(event_names.NODE_STOPPED)

    async def run_until_stopped(self) -> None:
        """Start, serve until cancelled (Ctrl+C), then shut down cleanly."""
        await self.start()
        try:
            if self._server_task is not None:
                await self._server_task
        finally:
            await self.stop()

    def _create_services(
        self,
        catalogue: ExpertCatalogue,
        fit_checker: FitChecker,
        expert_vectors: Mapping[ExpertTypeId, list[float]],
    ) -> None:
        settings, adapters, profile = self._settings, self._adapters, self._get_profile()
        assert adapters is not None
        if Role.COORDINATOR in profile.roles:
            self.coordinator_service = CoordinatorService(
                node_id=profile.node_id,
                address=self.address,
                policy=self._create_policy(catalogue, fit_checker),
                repair_planner=RepairPlanner(
                    catalogue,
                    fit_checker,
                    is_model_aware=settings.placement.policy in MODEL_AWARE_POLICIES
                    and self._load_routing_profile() is not None,
                ),
                missing_type_finder=MissingTypeFinder(catalogue, fit_checker),
                demand_tracker=DemandTracker(adapters.registry),
                registry=adapters.registry,
                transport=adapters.transport,
                region_delays_ms=_load_region_delays(settings),
                skill_profiles=read_skill_profiles(self._catalogue_file.parent / "skills"),
            )
        if Role.HOST in profile.roles:
            self.host_service = HostService(
                profile=profile,
                catalogue=catalogue,
                model_server=adapters.model_server,
                registry=adapters.registry,
                clock=adapters.clock,
                safety_cap_tokens=settings.host.safety_cap_tokens,
            )
        routing = settings.routing
        self._registry_cache = RegistryCache(adapters.registry, catalogue)
        self._demand_recorder = DemandRecorder(
            profile.node_id, profile.region_id, adapters.registry, adapters.clock
        )
        self.question_service = QuestionService(
            catalogue=catalogue,
            expert_vectors=expert_vectors,
            embedder=adapters.embedder,
            matcher=ExpertMatcher(catalogue),
            selector=ExpertSelector(
                SelectionRule(routing.selection_rule),
                selection_ratio=routing.selection_ratio,
                selection_gap=routing.selection_gap,
                max_expert_types=routing.max_expert_types,
                min_expert_types=routing.min_expert_types,
            ),
            host_selector=HostSelector(
                LatencyEstimator(), min_expert_types=routing.min_expert_types
            ),
            agreement_checker=AgreementChecker(AnswerExtractor(), routing.agreement_similarity),
            decider=CombineDecider(),
            registry_cache=self._registry_cache,
            latency_tracker=LatencyTracker(adapters.clock, routing.penalty_box_s),
            transport=adapters.transport,
            clock=adapters.clock,
            default_deadline_s=routing.deadline_s,
            combiner_reserve_s=routing.combiner_reserve_s,
            demand_recorder=self._demand_recorder,
            accuracy_router=self._load_accuracy_router(),
            team_size=routing.team_size,
        )

    def _load_accuracy_router(self) -> AccuracyRouter | None:
        """With routing.method accuracy, the router from catalogue/routing/profile.json (D69).

        Without a profile the node falls back to similarity routing and says so.
        """
        if self._settings.routing.method != "accuracy":
            return None
        profile = self._load_routing_profile()
        if profile is None:
            logger.warning("node.routing.fallback", reason="no routing profile; using similarity")
            return None
        return AccuracyRouter(profile)

    def _load_routing_profile(self) -> RoutingProfile | None:
        """catalogue/routing/profile.json (written by guthi skills build), or None."""
        profile_file = self._catalogue_file.parent / "routing" / "profile.json"
        if not profile_file.exists():
            return None
        return RoutingProfile.model_validate_json(profile_file.read_text("utf-8"))

    def _create_policy(
        self, catalogue: ExpertCatalogue, fit_checker: FitChecker
    ) -> PlacementPolicy:
        """The configured policy; team_coverage without a routing profile falls back to gap
        filling and says so (like accuracy routing does)."""
        placement = self._settings.placement
        policy_name = placement.policy
        routing_profile = None
        if policy_name == "team_coverage":
            routing_profile = self._load_routing_profile()
            if routing_profile is None:
                logger.warning(
                    "node.placement.fallback", reason="no routing profile; using gap_filling"
                )
                policy_name = "gap_filling"
        return create_placement_policy(
            policy_name,
            catalogue,
            fit_checker,
            np.random.default_rng(RANDOM_POLICY_SEED),
            placement.combiners_required,
            routing_profile=routing_profile,
            team_size=self._settings.routing.team_size,
            combiner_calls_per_question=placement.combiner_calls_per_question,
        )

    async def _join_swarm(self, host: HostService) -> None:
        """POST /v1/join to the coordinator and load the assigned expert."""
        assert self._adapters is not None
        coordinator = (await self._adapters.registry.get(COORDINATOR_KEY)).get(CURRENT_SUBKEY)
        if coordinator is None:
            logger.warning(event_names.HOST_JOIN_FAILED, reason="no coordinator entry")
            return
        profile = self._get_profile()
        body = {
            "node_id": profile.node_id,
            "address": profile.address,
            "region_id": profile.region_id,
            "hardware": profile.hardware.model_dump(mode="json"),
        }
        try:
            reply = await self._adapters.transport.call(
                str(coordinator["address"]), "/v1/join", body, JOIN_TIMEOUT_S
            )
            raw_assignment = reply.get("assignment")
            if raw_assignment is None:
                return
            plan = await self._adapters.registry.get(PLAN_KEY)
            plan_version = int(plan.get(CURRENT_SUBKEY, {}).get("version", 0))
            await host.apply_assignment(Assignment.model_validate(raw_assignment), plan_version)
        except (GuthiError, ValueError) as error:
            logger.warning(event_names.HOST_JOIN_FAILED, reason=repr(error))

    async def _leave_swarm(self) -> None:
        assert self._adapters is not None
        coordinator = (await self._adapters.registry.get(COORDINATOR_KEY)).get(CURRENT_SUBKEY)
        if coordinator is None:
            return
        with contextlib.suppress(GuthiError):
            await self._adapters.transport.call(
                str(coordinator["address"]),
                "/v1/leave",
                {"node_id": self._get_profile().node_id},
                LEAVE_TIMEOUT_S,
            )

    async def _load_expert_vectors(
        self, catalogue: ExpertCatalogue, embedder: Embedder
    ) -> dict[ExpertTypeId, list[float]]:
        """Embed and average each type's examples, cached in data/cache by content hash."""
        examples = {
            t.expert_type_id: load_example_questions(self._catalogue_file, t)
            for t in catalogue.list_experts()
        }
        embedder_settings = self._settings.embedder.model_dump()
        digest = hashlib.sha256(
            json.dumps([examples, embedder_settings], sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = self._settings.data_directory / "cache" / f"expert_vectors-{digest}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return {ExpertTypeId(key): value for key, value in cached.items()}
        vectors = await build_expert_vectors(embedder, examples)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(vectors), encoding="utf-8")
        return vectors

    def _resolve_node_id(self) -> NodeId:
        """The configured id, or one created on first run and stored in the data directory."""
        if self._settings.node_id != "auto":
            return NodeId(self._settings.node_id)
        id_file = self._settings.data_directory / "node_id"
        if id_file.exists():
            return NodeId(id_file.read_text(encoding="utf-8").strip())
        node_id = uuid.uuid4().hex[:12]
        id_file.parent.mkdir(parents=True, exist_ok=True)
        id_file.write_text(node_id, encoding="utf-8")
        return NodeId(node_id)

    async def _start_http_server(self, app: FastAPI) -> None:
        config = uvicorn.Config(
            app,
            host=self._settings.listen_host,
            port=self._settings.port,
            log_level="warning",
            lifespan="off",
        )
        self._server = _ServerWithoutSignalHandlers(config)
        self._server_task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            if self._server_task.done():
                self._server_task.result()  # raises the startup error
                raise RuntimeError("the HTTP server stopped during startup")
            await asyncio.sleep(0.05)

    def _start_loop(self, interval_s: float, action: Callable[[], Awaitable[None]]) -> None:
        """Run action every interval_s; failures are logged and the loop continues."""
        assert self._adapters is not None
        name = getattr(action, "__name__", "loop")
        self._start_task(run_periodically(self._adapters.clock, interval_s, action, name))

    def _start_task(self, work: Coroutine[Any, Any, None]) -> None:
        self._loops.append(asyncio.create_task(work))

    @staticmethod
    def _discard_result(
        action: Callable[[], Awaitable[object]],
    ) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            await action()

        run.__name__ = getattr(action, "__name__", "loop")
        return run

    def _get_profile(self) -> NodeProfile:
        assert self.profile is not None
        return self.profile

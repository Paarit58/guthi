"""Composition root of emulation: run a scenario's nodes as real processes on one machine.

Each virtual node is a `guthi node` child process (started with sys.executable, so it works
on every OS) with its own port, region, hardware class and emulated network. The launcher
starts the coordinator, then the others, waits for placement, runs churn and the workload,
stops everything and writes data/runs/<run_id>/.
"""

import asyncio
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import httpx
import numpy as np
import structlog
import yaml

from guthi.adapters.clock.system_clock import SystemClock
from guthi.adapters.model_server.ollama_model_server import OllamaModelServer
from guthi.config.scenario_settings import HardwareClass, ScenarioSettings
from guthi.config.settings_loader import (
    load_example_questions,
    load_expert_catalogue,
    load_hardware_classes,
    load_scenario_settings,
)
from guthi.domain.errors import GuthiError
from guthi.emulation.churn_controller import ChurnAction, ChurnController, ChurnEvent
from guthi.emulation.run_summary import merge_node_logs, summarise_run
from guthi.services.node.hardware_profiler import HardwareProfiler

LISTEN_HOST = "127.0.0.1"
HEALTH_TIMEOUT_S = 120.0
PLACEMENT_TIMEOUT_S = 600.0  # first pulls of large models can be slow
STOP_TIMEOUT_S = 10.0
ASK_MARGIN_S = 15.0  # HTTP timeout = deadline + this
DHT_ADDRESSES_FILE_NAME = "dht_addresses.txt"

logger = structlog.get_logger()


@dataclass
class VirtualNode:
    """One emulated machine and its process."""

    name: str
    region_id: str
    hardware_name: str
    hardware: HardwareClass
    is_coordinator: bool
    is_churning: bool
    port: int
    directory: Path
    process: subprocess.Popen[bytes] | None = None
    log_handle: IO[bytes] | None = None
    is_online: bool = False

    @property
    def address(self) -> str:
        return f"http://{LISTEN_HOST}:{self.port}"

    @property
    def config_file(self) -> Path:
        return self.directory / "node.yaml"

    @property
    def log_file(self) -> Path:
        return self.directory / "node.log"


@dataclass(frozen=True)
class WorkloadQuestion:
    """A question the workload sends, with an id so results can be scored later."""

    question_id: str
    text: str


@dataclass
class _RunRecords:
    results: list[dict[str, Any]] = field(default_factory=list)
    churn_events: list[dict[str, Any]] = field(default_factory=list)


class SwarmLauncher:
    """Runs one emulation scenario from start to summary."""

    def __init__(
        self,
        scenario_file: Path,
        runs_directory: Path = Path("data/runs"),
        workload_questions: list[WorkloadQuestion] | None = None,
    ) -> None:
        self._scenario_file = scenario_file
        self._scenario: ScenarioSettings = load_scenario_settings(scenario_file)
        # Benchmark questions (experiments) instead of catalogue examples; each sent once.
        self._workload_questions = workload_questions
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + scenario_file.stem
        self.run_directory = runs_directory / run_id
        self._clock = SystemClock()
        self._nodes: list[VirtualNode] = []
        self._records = _RunRecords()
        self._node_choice_generator = np.random.default_rng(self._scenario.seed + 2)

    async def run(self) -> dict[str, Any]:
        """Run the scenario and return the summary (also written to summary.json)."""
        self.run_directory.mkdir(parents=True, exist_ok=False)
        (self.run_directory / "scenario.yaml").write_text(
            self._scenario_file.read_text(encoding="utf-8"), encoding="utf-8"
        )
        async with httpx.AsyncClient() as client:
            reference_tokens_per_s = await self._prepare_model_server(client)
            self._create_nodes(reference_tokens_per_s)
            try:
                await self._start_swarm(client)
                await self._wait_for_placement(client)
                started_s = self._clock.now_s()
                await asyncio.gather(
                    self._run_churn(),
                    self._run_workload(client, started_s),
                )
            finally:
                self._stop_all()
        return self._write_outputs(reference_tokens_per_s)

    # ---------------------------------------------------------------- preparation

    async def _prepare_model_server(self, client: httpx.AsyncClient) -> float:
        """Check Ollama and pull models, then measure this machine's reference speed."""
        scenario = self._scenario
        classes = load_hardware_classes(scenario.hardware_classes_file)
        if scenario.model_server.kind != "ollama":
            return classes.reference_tokens_per_s
        if os.environ.get("OLLAMA_NUM_PARALLEL") != "1":
            logger.warning(
                "emulation.ollama.parallel",
                message="set OLLAMA_NUM_PARALLEL=1 for Ollama so requests queue predictably",
            )
        server = OllamaModelServer(client, scenario.model_server.url)
        catalogue = load_expert_catalogue(scenario.catalogue_file)
        try:
            for expert_type in catalogue.list_expert_types():
                for variant in expert_type.variants:
                    logger.info("emulation.model.checking", ollama_model=variant.ollama_model)
                    await server.ensure_loaded(variant.ollama_model)
                    await server.unload(variant.ollama_model)
            smallest = min(
                (v for t in catalogue.list_experts() for v in t.variants),
                key=lambda variant: variant.memory_gb,
            )
            return await HardwareProfiler(server).benchmark_tokens_per_s(smallest.ollama_model)
        except GuthiError as error:
            raise RuntimeError(
                f"Ollama is not ready at {scenario.model_server.url}: {error}"
            ) from error

    def _create_nodes(self, reference_tokens_per_s: float) -> None:
        """Name, place and configure every virtual node."""
        scenario = self._scenario
        classes = load_hardware_classes(scenario.hardware_classes_file)
        used_classes = {group.hardware for group in scenario.nodes}
        unknown = used_classes - set(classes.classes)
        if unknown:
            raise ValueError(f"unknown hardware classes: {sorted(unknown)}")
        # Padding can only slow a node down, so the scenario's fastest class runs at this
        # machine's real speed and every other class keeps its speed ratio to it.
        fastest_factor = min(classes.classes[name].speed_factor for name in used_classes)
        for group in sorted(scenario.nodes, key=lambda g: not g.coordinator):
            for _ in range(group.count):
                index = len(self._nodes)
                self._nodes.append(
                    VirtualNode(
                        name=f"n{index:02d}-{group.region_id}-{group.hardware}",
                        region_id=group.region_id,
                        hardware_name=group.hardware,
                        hardware=classes.classes[group.hardware],
                        is_coordinator=group.coordinator,
                        is_churning=group.churn and not group.coordinator,
                        port=_find_free_port(),
                        directory=self.run_directory / "nodes" / f"n{index:02d}",
                    )
                )
        address_regions = {node.address: node.region_id for node in self._nodes}
        coordinator = self._nodes[0]
        for index, node in enumerate(self._nodes):
            speed_factor = node.hardware.speed_factor / fastest_factor
            settings: dict[str, Any] = {
                "swarm_name": f"emulation-{self.run_directory.name}",
                "node_id": node.name,
                "region_id": node.region_id,
                "listen_host": LISTEN_HOST,
                "port": node.port,
                "data_directory": str(node.directory.resolve()),
                "share": True,
                "coordinator": node.is_coordinator,
                "regions_file": str(self._write_regions_file().resolve()),
                "dht": {"listen_addresses": [f"/ip4/{LISTEN_HOST}/tcp/0"]},
                "registry": {"kind": scenario.registry_kind}
                | ({} if node.is_coordinator else {"relay_address": coordinator.address}),
                "model_server": scenario.model_server.model_dump(mode="json"),
                "embedder": scenario.embedder.model_dump(mode="json"),
                "hardware": {
                    "accelerator": node.hardware.accelerator,
                    "model_memory_gb": node.hardware.model_memory_gb,
                    "tokens_per_s": reference_tokens_per_s / speed_factor,
                    "benchmark_model_memory_gb": load_hardware_classes(
                        scenario.hardware_classes_file
                    ).reference_model_memory_gb,
                },
                "placement": scenario.placement.model_dump(mode="json"),
                "routing": scenario.routing.model_dump(mode="json"),
                "emulation": {
                    "speed_factor": speed_factor,
                    "address_regions": address_regions,
                    "jitter_ratio": scenario.network.jitter_ratio,
                    "loss_rate": scenario.network.loss_rate,
                    "seed": scenario.seed * 1000 + index,
                },
                "logging": {"directory": str(node.directory.resolve()), "level": "INFO"},
            }
            if scenario.registry_kind != "relay":
                settings["registry"].pop("relay_address", None)
            node.directory.mkdir(parents=True, exist_ok=True)
            node.config_file.write_text(yaml.safe_dump(settings, sort_keys=False), "utf-8")

    def _write_regions_file(self) -> Path:
        """The scenario's region delays, multiplied by network.delay_multiplier."""
        scenario = self._scenario
        multiplier = scenario.network.delay_multiplier
        if multiplier == 1.0:
            return scenario.regions_file
        table = yaml.safe_load(scenario.regions_file.read_text("utf-8"))
        table["round_trip_ms"] = {
            source: {target: delay_ms * multiplier for target, delay_ms in row.items()}
            for source, row in table["round_trip_ms"].items()
        }
        scaled_file = self.run_directory / "regions.yaml"
        scaled_file.write_text(yaml.safe_dump(table, sort_keys=False), "utf-8")
        return scaled_file

    # ---------------------------------------------------------------- processes

    async def _start_swarm(self, client: httpx.AsyncClient) -> None:
        coordinator, others = self._nodes[0], self._nodes[1:]
        self._start_process(coordinator)
        await self._wait_for_health(client, coordinator)
        if self._scenario.registry_kind == "hivemind":
            addresses = await self._read_dht_addresses(coordinator)
            for node in others:
                self._set_bootstrap_addresses(node, addresses)
        for node in others:
            self._start_process(node)
        await asyncio.gather(*(self._wait_for_health(client, node) for node in others))

    def _start_process(self, node: VirtualNode) -> None:
        node.log_handle = node.log_file.open("ab")
        node.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "guthi",
                "node",
                "--config",
                str(node.config_file),
                "--catalogue",
                str(self._scenario.catalogue_file.resolve()),
            ],
            stdout=node.log_handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        node.is_online = True

    def _kill_process(self, node: VirtualNode) -> None:
        """Abrupt departure: no goodbye to the coordinator."""
        node.is_online = False
        if node.process is not None and node.process.poll() is None:
            node.process.kill()
            node.process.wait(timeout=STOP_TIMEOUT_S)
        if node.log_handle is not None:
            node.log_handle.close()
            node.log_handle = None

    def _stop_all(self) -> None:
        for node in reversed(self._nodes):
            if node.process is not None and node.process.poll() is None:
                node.process.terminate()
        for node in self._nodes:
            if node.process is not None:
                try:
                    node.process.wait(timeout=STOP_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    node.process.kill()
            if node.log_handle is not None:
                node.log_handle.close()
                node.log_handle = None
            node.is_online = False

    async def _wait_for_health(self, client: httpx.AsyncClient, node: VirtualNode) -> None:
        deadline_s = self._clock.now_s() + HEALTH_TIMEOUT_S
        while self._clock.now_s() < deadline_s:
            if node.process is not None and node.process.poll() is not None:
                raise RuntimeError(f"{node.name} exited; see {node.log_file}")
            with contextlib.suppress(httpx.HTTPError):
                if (await client.get(node.address + "/v1/health", timeout=2)).is_success:
                    return
            await asyncio.sleep(0.25)
        raise RuntimeError(f"{node.name} did not become healthy; see {node.log_file}")

    async def _read_dht_addresses(self, node: VirtualNode) -> list[str]:
        addresses_file = node.directory / DHT_ADDRESSES_FILE_NAME
        for _ in range(100):
            if addresses_file.exists() and addresses_file.read_text("utf-8").strip():
                return addresses_file.read_text("utf-8").split()
            await asyncio.sleep(0.1)
        raise RuntimeError(f"{node.name} wrote no DHT addresses")

    @staticmethod
    def _set_bootstrap_addresses(node: VirtualNode, addresses: list[str]) -> None:
        settings = yaml.safe_load(node.config_file.read_text("utf-8"))
        settings["bootstrap_addresses"] = addresses
        node.config_file.write_text(yaml.safe_dump(settings, sort_keys=False), "utf-8")

    async def _wait_for_placement(self, client: httpx.AsyncClient) -> None:
        """Wait until every host-role node has its assignment in the plan."""
        coordinator = self._nodes[0]
        host_names = set()
        for node in self._nodes:
            profile = (await client.get(node.address + "/v1/profile", timeout=5)).json()
            if "host" in profile["roles"]:
                host_names.add(node.name)
        deadline_s = self._clock.now_s() + PLACEMENT_TIMEOUT_S
        while self._clock.now_s() < deadline_s:
            plan = (await client.get(coordinator.address + "/v1/plan", timeout=5)).json()
            assigned = {a["node_id"] for a in plan["assignments"]}
            if host_names <= assigned:
                logger.info("emulation.placement.ready", plan=plan)
                await asyncio.sleep(3)  # let client caches refresh (every 2 s)
                return
            await asyncio.sleep(1)
        raise RuntimeError("hosts did not all get assignments in time")

    # ---------------------------------------------------------------- churn and workload

    async def _run_churn(self) -> None:
        scenario = self._scenario
        controller = ChurnController(
            np.random.default_rng(scenario.seed),
            scenario.churn.mean_online_s,
            scenario.churn.mean_offline_s,
        )
        churning = [node.name for node in self._nodes if node.is_churning]
        if not scenario.churn.is_enabled:
            churning = []
        events = controller.plan_events(churning, scenario.duration_s)
        by_name = {node.name: node for node in self._nodes}
        started_s = self._clock.now_s()

        async def apply(event: ChurnEvent) -> None:
            node = by_name[event.node_name]
            if event.action is ChurnAction.STOP:
                self._kill_process(node)
            else:
                self._start_process(node)
            self._records.churn_events.append(
                {
                    "at_s": round(self._clock.now_s() - started_s, 3),
                    "node": node.name,
                    "action": str(event.action),
                }
            )

        await ChurnController.run_events(events, self._clock, apply)

    async def _run_workload(self, client: httpx.AsyncClient, started_s: float) -> None:
        scenario = self._scenario
        generator = np.random.default_rng(scenario.seed + 1)
        catalogue = load_expert_catalogue(scenario.catalogue_file)
        if self._workload_questions is not None:
            order = generator.permutation(len(self._workload_questions))
            queue = [self._workload_questions[int(i)] for i in order]
        else:
            examples = [
                text
                for expert_type in catalogue.list_experts()
                for text in load_example_questions(scenario.catalogue_file, expert_type)
            ]
            queue = []
        regions = list(scenario.workload.region_mix)
        shares = np.array([scenario.workload.region_mix[r] for r in regions], dtype=float)
        pending: set[asyncio.Task[None]] = set()
        end_s = started_s + scenario.duration_s
        while True:
            wait_s = float(generator.exponential(1.0 / scenario.workload.rate_per_s))
            if self._clock.now_s() + wait_s >= end_s:
                break
            await asyncio.sleep(wait_s)
            region_id = regions[int(generator.choice(len(regions), p=shares / shares.sum()))]
            if self._workload_questions is not None:
                if not queue:
                    break  # every benchmark question has been sent
                question = queue.pop(0)
            else:
                text = examples[int(generator.integers(len(examples)))]
                question = WorkloadQuestion(question_id="", text=text)
            task = asyncio.create_task(
                self._ask(client, region_id, question, self._clock.now_s() - started_s)
            )
            pending.add(task)
            task.add_done_callback(pending.discard)
        if pending:
            await asyncio.wait(pending)

    async def _ask(
        self,
        client: httpx.AsyncClient,
        region_id: str,
        question: WorkloadQuestion,
        sent_at_s: float,
    ) -> None:
        candidates = [n for n in self._nodes if n.region_id == region_id and n.is_online]
        record: dict[str, Any] = {
            "sent_at_s": round(sent_at_s, 3),
            "region_id": region_id,
            "question": question.text,
            "benchmark_question_id": question.question_id,
        }
        if not candidates:
            self._records.results.append(record | {"status": "skipped"})
            return
        node = candidates[int(self._node_choice_generator.integers(len(candidates)))]
        record["node"] = node.name
        timeout_s = self._scenario.routing.deadline_s + ASK_MARGIN_S
        try:
            response = await client.post(
                node.address + "/v1/ask", json={"text": question.text}, timeout=timeout_s
            )
            response.raise_for_status()
            self._records.results.append(record | {"status": "answered"} | response.json())
        except httpx.HTTPError as error:
            self._records.results.append(record | {"status": "failed", "error": repr(error)})

    # ---------------------------------------------------------------- outputs

    def _write_outputs(self, reference_tokens_per_s: float) -> dict[str, Any]:
        run_directory = self.run_directory
        _write_json_lines(run_directory / "results.jsonl", self._records.results)
        _write_json_lines(run_directory / "churn.jsonl", self._records.churn_events)
        events = merge_node_logs(
            {node.name: node.log_file for node in self._nodes}, run_directory / "events.jsonl"
        )
        summary = {
            "run_id": run_directory.name,
            "git_commit": _read_git_commit(),
            "scenario_file": str(self._scenario_file),
            "duration_s": self._scenario.duration_s,
            "node_count": len(self._nodes),
            "reference_tokens_per_s": round(reference_tokens_per_s, 2),
            "nodes": {
                node.name: {"region_id": node.region_id, "hardware": node.hardware_name}
                for node in self._nodes
            },
        } | summarise_run(self._records.results, events, self._records.churn_events)
        (run_directory / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
        return summary


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((LISTEN_HOST, 0))
        return int(probe.getsockname()[1])


def _write_json_lines(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record) + "\n")


def _read_git_commit() -> str:
    """The commit of this checkout, so results can be reproduced; 'unknown' without git."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip()

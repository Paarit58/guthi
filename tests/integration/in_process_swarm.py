"""Run several NodeRuntimes in one process: shared InMemoryRegistry, calls routed to ASGI apps."""

import re
from pathlib import Path
from typing import Any

import httpx

from guthi.adapters.clock.system_clock import SystemClock
from guthi.adapters.model_server.replay_model_server import ReplayModelServer
from guthi.adapters.registry.in_memory_registry import InMemoryRegistry
from guthi.adapters.transport.http_transport import HttpTransport
from guthi.config.settings_loader import load_node_settings
from guthi.domain.errors import TransportError
from guthi.ports.model_server import GenerateResult
from guthi.services.node.node_runtime import NodeAdapters, NodeRuntime

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CATALOGUE_FILE = REPOSITORY_ROOT / "catalogue" / "experts.yaml"


class InProcessTransport:
    """A Transport that delivers each call to the target node's FastAPI app in this process."""

    def __init__(self) -> None:
        self._runtimes: dict[str, NodeRuntime] = {}
        self.unreachable_addresses: set[str] = set()  # calls fail as if the node had left

    def register(self, runtime: NodeRuntime) -> None:
        self._runtimes[runtime.address] = runtime

    async def call(
        self, target_address: str, path: str, body: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        if target_address.rstrip("/") in self.unreachable_addresses:
            raise TransportError(f"{target_address} unreachable")
        runtime = self._runtimes[target_address.rstrip("/")]
        assert runtime.app is not None, f"{target_address} has not started"
        transport = httpx.ASGITransport(app=runtime.app)
        async with httpx.AsyncClient(transport=transport, base_url=target_address) as client:
            return await HttpTransport(client).call(target_address, path, body, timeout_s)


class KeywordEmbedder:
    """Deterministic test embedder: one dimension per topic, chosen by keywords."""

    _TOPICS = [
        ("math", re.compile(r"\d")),
        ("code", re.compile(r"python|function|code|sql|git|javascript", re.IGNORECASE)),
        ("medical", re.compile(r"fever|symptom|dose|medicine|pain|disease", re.IGNORECASE)),
    ]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [1.0 if pattern.search(text) else 0.0 for _, pattern in self._TOPICS]
            vector.append(0.0 if any(vector) else 1.0)  # general
            vectors.append(vector)
        return vectors


def result(text: str, compute_s: float = 0.01) -> GenerateResult:
    return GenerateResult(text=text, prompt_tokens=20, output_tokens=40, compute_s=compute_s)


class InProcessSwarm:
    """Builds and stops nodes that share one registry and one transport."""

    def __init__(
        self,
        recordings: dict[tuple[str, str], GenerateResult],
        tmp_path: Path,
        catalogue_file: Path = CATALOGUE_FILE,
    ) -> None:
        self.catalogue_file = catalogue_file
        self.clock = SystemClock()
        self.registry = InMemoryRegistry(self.clock)
        self.transport = InProcessTransport()
        self.recordings = recordings
        self.tmp_path = tmp_path
        self.runtimes: list[NodeRuntime] = []
        self._next_port = 9100

    async def start_node(self, node_id: str, **overrides: Any) -> NodeRuntime:
        settings_values: dict[str, Any] = {
            "node_id": node_id,
            "port": self._next_port,
            "data_directory": str(self.tmp_path / node_id),
            "registry": {"kind": "in_memory"},
            "model_server": {"kind": "replay"},
            "embedder": {"kind": "hashing"},
            "hardware": {"accelerator": "metal", "model_memory_gb": 8.0, "tokens_per_s": 200.0},
            "placement": {"combiners_required": 1},
        }
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(settings_values.get(key), dict):
                settings_values[key] = {**settings_values[key], **value}
            else:
                settings_values[key] = value
        self._next_port += 1
        settings = load_node_settings(None, settings_values)
        adapters = NodeAdapters(
            model_server=ReplayModelServer(self.recordings, self.clock),
            registry=self.registry,
            transport=self.transport,
            embedder=KeywordEmbedder(),
            clock=self.clock,
        )
        runtime = NodeRuntime(settings, self.catalogue_file, adapters)
        self.transport.register(runtime)
        await runtime.start(should_serve_http=False)
        self.runtimes.append(runtime)
        return runtime

    async def stop(self) -> None:
        for runtime in reversed(self.runtimes):
            await runtime.stop()

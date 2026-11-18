"""Step 6: real node processes find each other through Hivemind; a killed host is detected
and its region's only copy is reassigned (marked dht)."""

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

pytestmark = pytest.mark.dht

CATALOGUE_FILE = Path(__file__).parent / "data" / "small_catalogue" / "experts.yaml"
DETECTION_LIMIT_S = 40.0  # profile expiry (30 s) + one membership check (10 s)
SLACK_S = 5.0  # process and DHT overhead


class NodeProcess:
    def __init__(self, name: str, port: int, directory: Path, **settings: Any) -> None:
        self.name = name
        self.address = f"http://127.0.0.1:{port}"
        self.directory = directory
        directory.mkdir(parents=True)
        values = {
            "swarm_name": "dht-test",
            "node_id": name,
            "port": port,
            "data_directory": str(directory),
            "registry": {"kind": "hivemind"},
            "dht": {"listen_addresses": ["/ip4/127.0.0.1/tcp/0"]},
            "model_server": {"kind": "replay"},
            "embedder": {"kind": "hashing"},
            "hardware": {"accelerator": "metal", "model_memory_gb": 8, "tokens_per_s": 300},
            "placement": {"combiners_required": 1},
        } | settings
        self.config_file = directory / "node.yaml"
        self.config_file.write_text(yaml.safe_dump(values), "utf-8")
        self.log = (directory / "node.log").open("wb")
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "guthi",
                "node",
                "--config",
                str(self.config_file),
                "--catalogue",
                str(CATALOGUE_FILE),
            ],
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

    def wait_until_healthy(self, timeout_s: float = 90) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            assert self.process.poll() is None, (self.directory / "node.log").read_text()
            try:
                if httpx.get(self.address + "/v1/health", timeout=1).is_success:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        raise AssertionError(f"{self.name} not healthy")

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.log.close()


def wait_for_assignment(coordinator: NodeProcess, node_id: str, timeout_s: float = 30) -> None:
    """A node serves HTTP before it has joined, so wait for its entry in the plan."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if node_id in read_plan(coordinator):
            return
        time.sleep(0.25)
    raise AssertionError(f"{node_id} got no assignment: {read_plan(coordinator)}")


def read_plan(coordinator: NodeProcess) -> dict[str, str]:
    plan = httpx.get(coordinator.address + "/v1/plan", timeout=5).json()
    return {a["node_id"]: a["expert_type_id"] for a in plan["assignments"]}


def test_killed_host_is_detected_and_replaced(tmp_path: Path) -> None:
    pytest.importorskip("hivemind")
    nodes: list[NodeProcess] = []
    try:
        coordinator = NodeProcess("coord", 9301, tmp_path / "coord", coordinator=True)
        nodes.append(coordinator)
        coordinator.wait_until_healthy()
        wait_for_assignment(coordinator, "coord")
        dht_addresses = (tmp_path / "coord" / "dht_addresses.txt").read_text("utf-8").split()
        for index, name in enumerate(["general-a", "math", "general-b"]):
            node = NodeProcess(
                name, 9302 + index, tmp_path / name, bootstrap_addresses=dht_addresses
            )
            nodes.append(node)
            node.wait_until_healthy()
            wait_for_assignment(coordinator, name)  # one at a time, so placement order is fixed

        assert read_plan(coordinator) == {
            "coord": "combiner",
            "general-a": "general",
            "math": "math",
            "general-b": "general",
        }

        math_node = nodes[2]
        math_node.process.kill()  # abrupt: no POST /v1/leave
        killed_at = time.monotonic()
        while time.monotonic() - killed_at < DETECTION_LIMIT_S + SLACK_S:
            plan = read_plan(coordinator)
            if "math" not in plan:
                break
            time.sleep(0.5)
        detected_after_s = time.monotonic() - killed_at
        print(f"departure detected and repaired after {detected_after_s:.1f} s")

        assert "math" not in plan
        assert sorted(plan.values()) == ["combiner", "general", "math"]
        assert detected_after_s <= DETECTION_LIMIT_S + SLACK_S
    finally:
        for node in nodes:
            node.stop()

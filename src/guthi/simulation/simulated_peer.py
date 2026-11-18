"""One simulated peer: online or offline, the expert it runs, and its request queue.

Mirrors the real host: one expert at a time, 2 workers on a GPU or Apple Silicon and 1 on
CPU, a request is dropped when it reaches the front and cannot finish in time, and every
answer takes its recorded compute time x the peer's speed factor.
"""

from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

import simpy

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.expert_announcement import ExpertAnnouncement
from guthi.domain.models.identifiers import ExpertTypeId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment


@dataclass
class SimulatedPeer:
    """A peer and its current state; the engine drives it."""

    profile: NodeProfile
    speed_factor: float  # answer time relative to the machine the traces were recorded on
    is_churning: bool
    is_online: bool = False
    epoch: int = 0  # grows each time the peer goes offline: in-flight work is lost
    assignment: Assignment | None = None
    tokens_per_s: float = 0.0  # estimated speed on the loaded model
    queue: simpy.Resource | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return self.profile.node_id

    @property
    def worker_count(self) -> int:
        return 1 if self.profile.hardware.accelerator == "cpu" else 2

    @property
    def queue_length(self) -> int:
        """Waiting plus running requests (what a real host announces)."""
        if self.queue is None:
            return 0
        return len(self.queue.queue) + self.queue.count

    def load(
        self, environment: simpy.Environment, assignment: Assignment, catalogue: ExpertCatalogue
    ) -> None:
        """Run a new expert from now on (its model has finished loading)."""
        expert_type = catalogue.get_expert_type(assignment.expert_type_id)
        memory_gb = next(
            (
                v.memory_gb
                for v in expert_type.variants
                if v.ollama_model == assignment.ollama_model
            ),
            expert_type.variants[0].memory_gb,
        )
        hardware = self.profile.hardware
        self.tokens_per_s = hardware.tokens_per_s * hardware.benchmark_model_memory_gb / memory_gb
        self.assignment = assignment
        self.queue = simpy.Resource(environment, capacity=self.worker_count)

    def go_offline(self) -> None:
        """Abrupt departure: the loaded model and every queued request are lost."""
        self.is_online = False
        self.epoch += 1
        self.assignment = None
        self.queue = None

    def build_announcement(self, plan_version: int) -> ExpertAnnouncement | None:
        if not self.is_online or self.assignment is None:
            return None
        return ExpertAnnouncement(
            node_id=self.profile.node_id,
            address=self.profile.address,
            region_id=self.profile.region_id,
            expert_type_id=self.assignment.expert_type_id,
            ollama_model=self.assignment.ollama_model,
            queue_length=self.queue_length,
            tokens_per_s=max(self.tokens_per_s, 1e-6),
            plan_version=plan_version,
        )

    def serve(
        self,
        environment: simpy.Environment,
        expert_type_id: ExpertTypeId,
        time_budget_s: float,
        compute_s: float,
        avg_answer_tokens: int,
    ) -> Generator[Any, Any, bool]:
        """Answer one request; True if an answer was produced in time.

        False when the peer is offline, runs another expert (409), drops the request at the
        front of its queue (410), or goes offline while working.
        """
        epoch = self.epoch
        deadline_s = environment.now + time_budget_s
        if not self.is_online or self.assignment is None or self.queue is None:
            return False
        if self.assignment.expert_type_id != expert_type_id:
            return False
        with self.queue.request() as slot:
            yield slot
            if self.epoch != epoch:
                return False
            expected_s = (
                avg_answer_tokens / self.tokens_per_s if self.tokens_per_s else float("inf")
            )
            if environment.now + expected_s > deadline_s:
                return False
            yield environment.timeout(compute_s * self.speed_factor)
        return self.epoch == epoch

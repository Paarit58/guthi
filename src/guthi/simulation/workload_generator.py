"""Questions arriving per region at the scenario rate, drawn from the benchmark test sample.

Question "vectors" are the precomputed matching scores from step 8: the scores are exactly
what the expert matcher computes from the vectors, so the simulator uses them directly.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from guthi.domain.models.identifiers import ExpertTypeId, RegionId
from guthi.evaluation.benchmark_loader import BenchmarkQuestion


@dataclass(frozen=True)
class Arrival:
    """One question entering the swarm."""

    at_s: float
    region_id: RegionId
    question: BenchmarkQuestion
    scores: dict[ExpertTypeId, float]


class WorkloadGenerator:
    """A seeded Poisson stream of questions (with replacement from the test sample)."""

    def __init__(
        self,
        questions: Sequence[BenchmarkQuestion],
        scores: dict[str, dict[ExpertTypeId, float]],
        region_mix: dict[RegionId, float],
        rate_per_s: float,
        generator: np.random.Generator,
    ) -> None:
        self._questions = [q for q in questions if q.question_id in scores]
        if not self._questions:
            raise ValueError("no test questions with matching scores; run guthi evaluate traces")
        self._scores = scores
        self._regions = list(region_mix)
        shares = np.array([region_mix[r] for r in self._regions], dtype=float)
        self._shares = shares / shares.sum()
        self._rate_per_s = rate_per_s
        self._generator = generator

    def list_arrivals(self, duration_s: float) -> list[Arrival]:
        """Every arrival before duration_s, in time order."""
        arrivals: list[Arrival] = []
        at_s = 0.0
        while True:
            at_s += float(self._generator.exponential(1.0 / self._rate_per_s))
            if at_s >= duration_s:
                return arrivals
            region_id = self._regions[
                int(self._generator.choice(len(self._regions), p=self._shares))
            ]
            question = self._questions[int(self._generator.integers(len(self._questions)))]
            arrivals.append(Arrival(at_s, region_id, question, self._scores[question.question_id]))

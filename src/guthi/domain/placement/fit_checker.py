"""Check whether a host can run a model variant: enough memory and fast enough."""

from guthi.domain.models.expert_type import ExpertRole, ExpertType, ExpertVariant
from guthi.domain.models.node_profile import NodeProfile


class FitChecker:
    """A variant fits a host when it fits in memory and answers within its time budget.

    Speed on a variant is estimated from the host's benchmark, assuming a model twice as
    big is about twice as slow. Experts get the expert time budget, combiners the reserve.
    """

    def __init__(self, expert_time_budget_s: float, combiner_reserve_s: float) -> None:
        self._expert_time_budget_s = expert_time_budget_s
        self._combiner_reserve_s = combiner_reserve_s

    def estimate_answer_time_s(
        self, host: NodeProfile, expert_type: ExpertType, variant: ExpertVariant
    ) -> float:
        """Return the estimated seconds to write a typical answer; infinite if unmeasured."""
        hardware = host.hardware
        estimated_tokens_per_s = (
            hardware.tokens_per_s * hardware.benchmark_model_memory_gb / variant.memory_gb
        )
        if estimated_tokens_per_s <= 0:
            return float("inf")
        return expert_type.avg_answer_tokens / estimated_tokens_per_s

    def can_run(self, host: NodeProfile, expert_type: ExpertType, variant: ExpertVariant) -> bool:
        """Return whether the variant fits the host's model memory and time budget."""
        if variant.memory_gb > host.hardware.model_memory_gb:
            return False
        budget_s = (
            self._combiner_reserve_s
            if expert_type.role is ExpertRole.COMBINER
            else self._expert_time_budget_s
        )
        return self.estimate_answer_time_s(host, expert_type, variant) <= budget_s

    def find_largest_fitting_variant(
        self, host: NodeProfile, expert_type: ExpertType
    ) -> ExpertVariant | None:
        """Return the largest variant of the type that fits the host, or None."""
        for variant in reversed(expert_type.variants):  # variants are smallest first
            if self.can_run(host, expert_type, variant):
                return variant
        return None

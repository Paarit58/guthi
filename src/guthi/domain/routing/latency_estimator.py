"""Estimate how long a host takes to answer: delay + (queue + 1) x answer time."""


class LatencyEstimator:
    """The time estimate routing uses to compare hosts."""

    def estimate_latency_s(
        self,
        network_delay_s: float,
        queue_length: int,
        avg_answer_tokens: int,
        tokens_per_s: float,
    ) -> float:
        """Return the estimated seconds until the answer arrives; infinite if speed is 0."""
        if tokens_per_s <= 0:
            return float("inf")
        return network_delay_s + (queue_length + 1) * avg_answer_tokens / tokens_per_s

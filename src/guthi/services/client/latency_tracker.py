"""The client's own view of each host: running average network delay and a penalty box."""

from guthi.domain.models.identifiers import NodeId
from guthi.ports.clock import Clock

DELAY_SMOOTHING = 0.3  # weight of the newest measurement


class LatencyTracker:
    """Delay = the client's request time minus the host's own answer time."""

    def __init__(self, clock: Clock, penalty_box_s: float) -> None:
        self._clock = clock
        self._penalty_box_s = penalty_box_s
        self._delays_s: dict[NodeId, float] = {}
        self._penalised_until_s: dict[NodeId, float] = {}

    def record_delay(self, node_id: NodeId, network_delay_s: float) -> None:
        """Add one measured delay to the host's running average."""
        delay_s = max(network_delay_s, 0.0)
        previous_s = self._delays_s.get(node_id)
        self._delays_s[node_id] = (
            delay_s
            if previous_s is None
            else (1 - DELAY_SMOOTHING) * previous_s + DELAY_SMOOTHING * delay_s
        )

    def record_failure(self, node_id: NodeId) -> None:
        """Skip this host for penalty_box_s (faster than waiting for DHT expiry)."""
        self._penalised_until_s[node_id] = self._clock.now_s() + self._penalty_box_s

    def get_delays_s(self) -> dict[NodeId, float]:
        """The running average delay per host measured so far."""
        return dict(self._delays_s)

    def list_penalised_node_ids(self) -> set[NodeId]:
        """Hosts still in the penalty box."""
        now_s = self._clock.now_s()
        return {node_id for node_id, until_s in self._penalised_until_s.items() if until_s > now_s}

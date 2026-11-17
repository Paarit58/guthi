"""Build SwarmState objects for placement tests."""

from guthi.domain.models.identifiers import ExpertTypeId, RegionId
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import PlacementPlan
from guthi.domain.placement.placement_policy import SwarmState

from tests.factories import make_assignment


def build_swarm(
    hosts_with_types: list[tuple[NodeProfile, str | None]],
    demand: dict[tuple[str, str], int] | None = None,
    region_delays_ms: dict[tuple[str, str], float] | None = None,
) -> SwarmState:
    """A swarm of live hosts, each with its assigned type or None."""
    return SwarmState(
        plan=PlacementPlan(
            version=1,
            assignments=[
                make_assignment(host.node_id, expert_type_id)
                for host, expert_type_id in hosts_with_types
                if expert_type_id is not None
            ],
        ),
        live_hosts=[host for host, _ in hosts_with_types],
        demand={
            (RegionId(region), ExpertTypeId(expert_type)): count
            for (region, expert_type), count in (demand or {}).items()
        },
        region_delays_ms={
            (RegionId(a), RegionId(b)): delay_ms
            for (a, b), delay_ms in (region_delays_ms or {}).items()
        },
    )

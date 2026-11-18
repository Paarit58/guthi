"""DHT key names and their refresh and expiry times (how-it-works.md, The DHT noticeboard).

Expiry is three times the refresh interval (four for the plan), so one missed heartbeat
never removes a healthy entry.
"""

from guthi.domain.models.identifiers import ExpertTypeId

NODES_KEY = "nodes"  # subkey: node id -> NodeProfile
PLAN_KEY = "plan"  # subkey: current -> PlacementPlan
STATS_KEY = "stats"  # subkey: node id -> DemandStats
COORDINATOR_KEY = "coordinator"  # subkey: current -> {node_id, address}
CURRENT_SUBKEY = "current"

NODE_PROFILE_REFRESH_S = 10.0
NODE_PROFILE_TTL_S = 30.0
EXPERT_ANNOUNCEMENT_REFRESH_S = 5.0
EXPERT_ANNOUNCEMENT_TTL_S = 15.0
PLAN_REFRESH_S = 30.0
PLAN_TTL_S = 120.0
STATS_REFRESH_S = 30.0
STATS_TTL_S = 90.0
COORDINATOR_REFRESH_S = 10.0
COORDINATOR_TTL_S = 30.0
CLIENT_CACHE_REFRESH_S = 2.0
SKILLS_REFRESH_S = 300.0  # research layer: skill profiles change only with the catalogue
SKILLS_TTL_S = 900.0
PLAN_CHECK_S = 15.0  # hosts read the plan: safety net for a failed /v1/assign


def build_skills_key(expert_type_id: ExpertTypeId) -> str:
    """Return the key of one type's skill profile (subkey: current; research layer)."""
    return f"skills/{expert_type_id}"


def build_experts_key(expert_type_id: ExpertTypeId) -> str:
    """Return the key under which hosts of one expert type announce (subkey: node id)."""
    return f"experts/{expert_type_id}"

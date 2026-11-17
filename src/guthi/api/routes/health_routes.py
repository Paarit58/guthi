"""GET /v1/health and GET /v1/profile, mounted on every node."""

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter

from guthi.domain.models.node_profile import NodeProfile
from guthi.ports.clock import Clock


def create_health_router(get_profile: Callable[[], NodeProfile], clock: Clock) -> APIRouter:
    """Liveness and the node's profile."""
    router = APIRouter(prefix="/v1")
    started_s = clock.now_s()

    @router.get("/health")
    async def get_health() -> dict[str, Any]:
        profile = get_profile()
        return {
            "node_id": profile.node_id,
            "roles": sorted(profile.roles),
            "uptime_s": clock.now_s() - started_s,
        }

    @router.get("/profile")
    async def get_node_profile() -> NodeProfile:
        return get_profile()

    return router

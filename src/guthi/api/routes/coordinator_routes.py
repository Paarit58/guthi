"""POST /v1/join, POST /v1/leave and GET /v1/plan, mounted on the coordinator."""

from typing import Any

from fastapi import APIRouter

from guthi.api.schemas.join_schemas import JoinRequest, JoinResponse, LeaveRequest
from guthi.domain.models.node_profile import NodeProfile, Role
from guthi.domain.models.placement_plan import PlacementPlan
from guthi.services.coordinator.coordinator_service import CoordinatorService


def create_coordinator_router(coordinator: CoordinatorService) -> APIRouter:
    """Joins, leaves and the current plan."""
    router = APIRouter(prefix="/v1")

    @router.post("/join")
    async def join(request: JoinRequest) -> JoinResponse:
        host = NodeProfile(
            node_id=request.node_id,
            address=request.address,
            region_id=request.region_id,
            roles=frozenset({Role.CLIENT, Role.HOST}),
            share=True,
            hardware=request.hardware,
        )
        return JoinResponse(assignment=await coordinator.handle_join(host))

    @router.post("/leave")
    async def leave(request: LeaveRequest) -> dict[str, Any]:
        await coordinator.handle_leave(request.node_id)
        return {}

    @router.get("/plan")
    async def get_plan() -> PlacementPlan:
        return coordinator.plan

    return router

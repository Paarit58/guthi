"""POST /v1/assign, POST /v1/generate and GET /v1/status, mounted on hosts."""

import asyncio
from typing import Any

import structlog
from fastapi import APIRouter

from guthi.api.schemas.assign_schemas import AssignRequest
from guthi.api.schemas.generate_schemas import GenerateRequest
from guthi.domain.models.answer import ExpertAnswer
from guthi.services.host.host_service import HostService

logger = structlog.get_logger()


def create_host_router(host: HostService) -> APIRouter:
    """Assignments, answers and status."""
    router = APIRouter(prefix="/v1")
    background_tasks: set[asyncio.Task[None]] = set()

    @router.post("/assign")
    async def assign(request: AssignRequest) -> dict[str, Any]:
        # Loading can take minutes, so reply at once and load in the background.
        task = asyncio.create_task(_apply(host, request))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
        return {}

    @router.post("/generate")
    async def generate(request: GenerateRequest) -> ExpertAnswer:
        return await host.generate(
            question_id=request.question_id,
            expert_type_id=request.expert_type_id,
            system_prompt=request.system_prompt,
            user_prompt=request.user_prompt,
            time_budget_s=request.time_budget_s,
        )

    @router.get("/status")
    async def get_status() -> dict[str, Any]:
        return host.build_status()

    return router


async def _apply(host: HostService, request: AssignRequest) -> None:
    try:
        await host.apply_assignment(request.assignment, request.plan_version)
    except Exception as error:  # noqa: BLE001 - a background task must log, not crash
        logger.error("host.assign.failed", error=repr(error))

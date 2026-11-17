"""Build one node's FastAPI app with routers for the roles it holds."""

from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from guthi.api.routes.client_routes import create_client_router
from guthi.api.routes.coordinator_routes import create_coordinator_router
from guthi.api.routes.health_routes import create_health_router
from guthi.api.routes.host_routes import create_host_router
from guthi.api.routes.registry_relay_routes import create_registry_relay_router
from guthi.domain.errors import (
    DeadlineExceededError,
    ExpertNotLoadedError,
    GuthiError,
    ModelServerError,
)
from guthi.domain.models.node_profile import NodeProfile
from guthi.ports.clock import Clock
from guthi.ports.registry import Registry
from guthi.services.client.question_service import QuestionService
from guthi.services.coordinator.coordinator_service import CoordinatorService
from guthi.services.host.host_service import HostService

# Domain errors and the HTTP status each one maps to.
_ERROR_STATUS_CODES: list[tuple[type[GuthiError], int]] = [
    (ExpertNotLoadedError, 409),  # the client treats the host as unavailable
    (DeadlineExceededError, 410),  # dropped: it could not finish in time
    (ModelServerError, 502),
    (GuthiError, 500),
]


def create_app(
    get_profile: Callable[[], NodeProfile],
    clock: Clock,
    question_service: QuestionService | None = None,
    host_service: HostService | None = None,
    coordinator_service: CoordinatorService | None = None,
    relay_registry: Registry | None = None,
) -> FastAPI:
    """Return the app; routers are mounted only for the services given."""
    app = FastAPI(title="guthi node")
    app.include_router(create_health_router(get_profile, clock))
    if question_service is not None:
        app.include_router(create_client_router(question_service))
    if host_service is not None:
        app.include_router(create_host_router(host_service))
    if coordinator_service is not None:
        app.include_router(create_coordinator_router(coordinator_service))
    if relay_registry is not None:
        app.include_router(create_registry_relay_router(relay_registry))

    @app.exception_handler(GuthiError)
    async def handle_domain_error(request: Request, error: GuthiError) -> JSONResponse:
        status_code = next(code for kind, code in _ERROR_STATUS_CODES if isinstance(error, kind))
        return JSONResponse(status_code=status_code, content={"error": str(error)})

    return app

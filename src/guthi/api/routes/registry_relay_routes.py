"""POST /v1/registry/put and /v1/registry/get: the coordinator's relay noticeboard
for nodes without Hivemind (emulation and tests only)."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from guthi.ports.registry import Registry


class RegistryPutRequest(BaseModel):
    """Store one entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1)
    subkey: str = Field(min_length=1)
    value: dict[str, Any]
    ttl_s: float = Field(gt=0)


class RegistryGetRequest(BaseModel):
    """Read every unexpired entry under one key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1)


def create_registry_relay_router(registry: Registry) -> APIRouter:
    """Expose the coordinator's own registry to other nodes."""
    router = APIRouter(prefix="/v1/registry")

    @router.post("/put")
    async def put_entry(request: RegistryPutRequest) -> dict[str, Any]:
        await registry.put(request.key, request.subkey, request.value, request.ttl_s)
        return {}

    @router.post("/get")
    async def get_entries(request: RegistryGetRequest) -> dict[str, Any]:
        return {"entries": await registry.get(request.key)}

    return router

"""Liveness/readiness endpoint. No secrets or raw content."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.dependencies import ContainerDep
from app.core.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(container: ContainerDep) -> HealthResponse:
    components: dict[str, str] = {}
    components["database"] = "ok" if await container.repository.ping() else "down"
    try:
        await container.store.client.collection_exists(container.store.collection)
        components["qdrant"] = "ok"
    except Exception:
        components["qdrant"] = "down"
    components.update(container.health_flags())
    status = (
        "ok"
        if all(value in {"ok", "configured"} for value in components.values())
        else "degraded"
    )
    return HealthResponse(status=status, components=components)

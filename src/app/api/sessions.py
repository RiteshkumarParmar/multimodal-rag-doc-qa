"""Session issuance. Workspace IDs are generated server-side only."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.dependencies import ContainerDep
from app.core.schemas import SessionResponse
from app.core.tokens import hash_token, new_session_token, new_workspace_id

router = APIRouter(tags=["sessions"])


@router.post("/sessions", response_model=SessionResponse)
async def create_session(container: ContainerDep) -> SessionResponse:
    token = new_session_token()
    workspace_id = new_workspace_id()
    record = await container.repository.create_session(
        workspace_id,
        hash_token(token),
        container.settings.session_token_ttl_hours,
    )
    return SessionResponse(
        session_token=token,
        workspace_id=record.workspace_id,
        expires_at=record.expires_at,
    )

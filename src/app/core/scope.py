"""Server-side workspace scope handling. Fail closed, always."""

from __future__ import annotations

from app.core.errors import ScopeError
from app.core.schemas import SessionRecord, WorkspaceScope


def scope_from_session(session: SessionRecord | None) -> WorkspaceScope:
    """The only supported way to build a scope: from a server-issued session."""

    if session is None:
        raise ScopeError("no server-issued session")
    if not session.workspace_id:
        raise ScopeError("session has no workspace")
    try:
        return WorkspaceScope(workspace_id=session.workspace_id)
    except ValueError as exc:  # fail closed
        raise ScopeError("session workspace is invalid") from exc


def require_workspace(workspace_id: str | None) -> WorkspaceScope:
    """Validate an internally obtained workspace id (e.g. from a stored file row)."""

    if not workspace_id:
        raise ScopeError("workspace is required")
    try:
        return WorkspaceScope(workspace_id=workspace_id)
    except ValueError as exc:
        raise ScopeError("workspace is invalid") from exc

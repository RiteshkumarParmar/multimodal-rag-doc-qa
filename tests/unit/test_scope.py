"""Unit tests: server-side scope and fail-closed filters."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from qdrant_client import models as qm

from app.core.errors import ScopeError
from app.core.schemas import SessionRecord, WorkspaceScope
from app.core.scope import require_workspace, scope_from_session
from app.retrieval.filters import build_scope_filter, require_filter


def session(workspace_id: str) -> SessionRecord:
    now = datetime.now(UTC)
    return SessionRecord(
        session_id="s1",
        workspace_id=workspace_id,
        token_hash="hash",
        created_at=now,
        expires_at=now + timedelta(hours=1),
    )


def test_scope_comes_from_session() -> None:
    scope = scope_from_session(session("workspace_abc123"))
    assert scope.workspace_id == "workspace_abc123"


def test_scope_fails_closed_without_session() -> None:
    with pytest.raises(ScopeError):
        scope_from_session(None)


def test_scope_rejects_invalid_workspace() -> None:
    with pytest.raises(ScopeError):
        require_workspace("not valid workspace!")


def test_filter_always_has_workspace_and_published_status() -> None:
    scope = WorkspaceScope(workspace_id="workspace_abc123")
    flt = build_scope_filter(scope)
    rendered = repr(flt)
    assert "workspace_abc123" in rendered
    assert "published" in rendered
    assert len(flt.must or []) == 2


def test_filter_requires_published_even_with_file_ids() -> None:
    scope = WorkspaceScope(workspace_id="workspace_abc123")
    flt = build_scope_filter(scope, file_ids=["f1", "f1", "f2"])
    assert len(flt.must or []) == 3
    assert isinstance(flt.must[2], qm.FieldCondition)


def test_require_filter_refuses_empty_filter() -> None:
    with pytest.raises(ScopeError):
        require_filter(qm.Filter())
    with pytest.raises(ScopeError):
        require_filter(None)

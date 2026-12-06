"""Security tests: retrieval fails closed when the scope filter cannot be built."""

from __future__ import annotations

import pytest
from qdrant_client import models as qm

from app.core.errors import ScopeError
from app.core.schemas import WorkspaceScope
from app.retrieval import store as store_module
from app.retrieval.filters import build_scope_filter, require_filter
from tests.conftest import create_session, pdf_bytes, running_app


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_filter_builder_rejects_invalid_workspace() -> None:
    with pytest.raises(ScopeError):
        build_scope_filter("not a valid workspace!")


def test_filter_builder_rejects_non_published_status() -> None:
    with pytest.raises(ScopeError):
        build_scope_filter("workspace_abc123", status="draft")


def test_guard_rejects_filter_without_published_status() -> None:
    unscoped = qm.Filter(
        must=[
            qm.FieldCondition(
                key="workspace_id", match=qm.MatchValue(value="workspace_abc123")
            )
        ]
    )
    with pytest.raises(ScopeError):
        require_filter(unscoped)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_filter_builder_failure_returns_error_not_unscoped_answer(
    tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as h:
        token, _ = await create_session(h.client)
        uploaded = await h.client.post(
            "/files",
            headers=auth(token),
            files={"file": ("handbook.pdf", pdf_bytes(), "application/pdf")},
        )
        assert uploaded.status_code == 202

        def explode(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise ScopeError("scope unavailable")

        monkeypatch.setattr(store_module, "build_scope_filter", explode)
        response = await h.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        assert response.status_code == 403
        assert response.json()["code"] == "scope_unavailable"
        assert "citations" not in response.json()


def test_scope_type_is_still_accepted() -> None:
    scope = WorkspaceScope(workspace_id="workspace_abc123")
    assert build_scope_filter(scope).must

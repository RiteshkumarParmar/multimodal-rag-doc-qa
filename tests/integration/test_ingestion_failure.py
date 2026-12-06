"""Integration tests: ingestion failures never publish partial chunks."""

from __future__ import annotations

import pytest

from app.core.errors import RetrievalError
from app.core.schemas import WorkspaceScope
from tests.conftest import create_session, pdf_bytes, running_app
from tests.fakes import FakeEmbedder


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class FailingEmbedder(FakeEmbedder):
    """Fails ingestion embedding but keeps query embedding usable."""

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RetrievalError("embedding provider unavailable")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_embedding_failure_marks_file_failed_and_publishes_nothing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path, embedder=FailingEmbedder()) as harness:
        token, workspace = await create_session(harness.client)
        response = await harness.client.post(
            "/files",
            headers=auth(token),
            files={"file": ("handbook.pdf", pdf_bytes(), "application/pdf")},
        )
        assert response.status_code == 202
        file_id = response.json()["file_id"]

        status = await harness.client.get(f"/files/{file_id}", headers=auth(token))
        assert status.json()["status"] == "failed"
        assert "embedding" not in (status.json()["error"] or "").lower()

        scope = WorkspaceScope(workspace_id=workspace)
        assert await harness.container.store.count_published(scope) == 0

        ask = await harness.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        assert ask.status_code == 200
        assert ask.json()["insufficient_evidence"] is True
        assert ask.json()["abstention_reason"] == "no_evidence"

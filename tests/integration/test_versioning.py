"""Integration tests: version supersession and full deletion cleanup."""

from __future__ import annotations

import pytest

from app.core.schemas import WorkspaceScope
from tests.conftest import create_session, pdf_bytes, running_app


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.release_gate
@pytest.mark.integration
@pytest.mark.asyncio
async def test_changed_upload_supersedes_previous_version(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as h:
        token, workspace = await create_session(h.client)
        scope = WorkspaceScope(workspace_id=workspace)

        first = await h.client.post(
            "/files",
            headers=auth(token),
            files={"file": ("handbook.pdf", pdf_bytes("version one"), "application/pdf")},
        )
        assert first.status_code == 202
        first_body = first.json()
        assert first_body["version"] == 1

        second = await h.client.post(
            "/files",
            headers=auth(token),
            files={"file": ("handbook.pdf", pdf_bytes("version two"), "application/pdf")},
        )
        assert second.status_code == 202
        second_body = second.json()
        assert second_body["file_id"] == first_body["file_id"]
        assert second_body["version"] == 2
        assert second_body["duplicate"] is False
        assert second_body["status"] == "ready"

        hits = await h.container.retriever.retrieve(
            "warranty period", scope, top_k=5
        )
        assert hits.candidates
        assert {item.chunk.version for item in hits.candidates} == {2}
        assert await h.container.store.count_published(scope) == 1

        files = (await h.client.get("/files", headers=auth(token))).json()["files"]
        assert len(files) == 1
        assert files[0]["version"] == 2

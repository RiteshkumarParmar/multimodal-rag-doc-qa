"""Security tests: workspace isolation with near-identical documents."""

from __future__ import annotations

import pytest

from app.core.schemas import WorkspaceScope
from tests.conftest import create_session, pdf_bytes, running_app


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def upload(client, token: str, name: str, text: str):  # type: ignore[no-untyped-def]
    return await client.post(
        "/files",
        headers=auth(token),
        files={"file": (name, pdf_bytes(text), "application/pdf")},
    )


@pytest.mark.release_gate
@pytest.mark.integration
@pytest.mark.asyncio
async def test_near_identical_documents_never_cross_workspaces(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as harness:
        token_a, workspace_a = await create_session(harness.client)
        token_b, workspace_b = await create_session(harness.client)
        assert workspace_a != workspace_b

        alpha = await upload(
            harness.client,
            token_a,
            "alpha-handbook.pdf",
            "The fictional Alpha warranty period is two years.",
        )
        beta = await upload(
            harness.client,
            token_b,
            "beta-handbook.pdf",
            "The fictional Alpha warranty period is two years.",
        )
        assert alpha.status_code == 202 and alpha.json()["status"] == "ready"
        assert beta.status_code == 202 and beta.json()["status"] == "ready"

        asked_a = await harness.client.post(
            "/ask", headers=auth(token_a), json={"question": "warranty period?"}
        )
        asked_b = await harness.client.post(
            "/ask", headers=auth(token_b), json={"question": "warranty period?"}
        )
        body_a = asked_a.json()
        body_b = asked_b.json()
        assert body_a["citations"][0]["file_name"] == "alpha-handbook.pdf"
        assert body_b["citations"][0]["file_name"] == "beta-handbook.pdf"
        assert set(body_a["evidence_ids"]).isdisjoint(body_b["evidence_ids"])

        scope_a = WorkspaceScope(workspace_id=workspace_a)
        scope_b = WorkspaceScope(workspace_id=workspace_b)
        assert await harness.container.store.count_published(scope_a) >= 1
        assert await harness.container.store.count_published(scope_b) >= 1

        other_file = await harness.client.get(
            f"/files/{alpha.json()['file_id']}", headers=auth(token_b)
        )
        assert other_file.status_code == 404

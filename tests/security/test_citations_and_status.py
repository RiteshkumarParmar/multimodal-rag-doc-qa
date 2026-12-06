"""Security tests: citations, claims, statuses and deletion."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.schemas import Chunk, DocumentStatus, FileType, WorkspaceScope
from tests.conftest import create_session, pdf_bytes, running_app
from tests.fakes import FakeClaimChecker, FakeEmbedder, FakeLLM, FakeSparseEncoder


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def upload(client, token: str, name: str = "handbook.pdf"):  # type: ignore[no-untyped-def]
    return await client.post(
        "/files",
        headers=auth(token),
        files={"file": (name, pdf_bytes(), "application/pdf")},
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_valid_id_with_unsupported_claim_is_flagged(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path, claim_checker=FakeClaimChecker(supported=False)) as h:
        token, _ = await create_session(h.client)
        await upload(h.client, token)
        response = await h.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        body = response.json()
        assert body["insufficient_evidence"] is True
        assert body["abstention_reason"] == "unsupported_claim"
        assert body["citations"] == []


@pytest.mark.release_gate
@pytest.mark.integration
@pytest.mark.asyncio
async def test_invalid_citation_is_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path, llm=FakeLLM(citations=["f" * 40])) as h:
        token, _ = await create_session(h.client)
        await upload(h.client, token)
        response = await h.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        body = response.json()
        assert body["insufficient_evidence"] is True
        assert body["abstention_reason"] == "invalid_citation"
        assert body["citations"] == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unsupported_guarantee_or_timeline_is_blocked_deterministically(
    tmp_path,
) -> None:  # type: ignore[no-untyped-def]
    llm = FakeLLM(answer="We guarantee a refund within 30 days.")
    async with running_app(tmp_path, llm=llm) as h:
        token, _ = await create_session(h.client)
        await upload(h.client, token)
        response = await h.client.post(
            "/ask", headers=auth(token), json={"question": "refund?"}
        )
        body = response.json()
        assert body["insufficient_evidence"] is True
        assert body["abstention_reason"] == "unsupported_risky_claim"
        assert body["citations"] == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_only_published_chunks_are_retrievable(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as h:
        token, workspace = await create_session(h.client)
        scope = WorkspaceScope(workspace_id=workspace)
        text = "The fictional warranty period is two years."
        chunks: list[Chunk] = []
        for status in (
            DocumentStatus.DRAFT,
            DocumentStatus.SUPERSEDED,
            DocumentStatus.PUBLISHED,
            DocumentStatus.DELETED,
        ):
            chunks.append(
                Chunk(
                    chunk_id=f"{status.value:0<12}"[:40],
                    file_id=f"file-{status.value}",
                    file_name=f"{status.value}.pdf",
                    file_type=FileType.PDF,
                    workspace_id=workspace,
                    version=1,
                    status=status,
                    page=1,
                    content_hash=f"{status.value:0<40}"[:40],
                    text=text,
                )
            )
        embedder = FakeEmbedder()
        sparse = FakeSparseEncoder()
        dense = await embedder.embed_documents([chunk.text for chunk in chunks])
        sparse_vectors = await sparse.encode_documents([chunk.text for chunk in chunks])
        await h.container.store.upsert_chunks(chunks, dense, sparse_vectors)

        hits = await h.container.store.hybrid_search(
            scope,
            dense_query=await embedder.embed_query("warranty period"),
            sparse_query=await sparse.encode_query("warranty period"),
            limit=10,
            prefetch_limit=10,
        )
        assert [chunk.status for chunk, _ in hits] == [DocumentStatus.PUBLISHED]

        response = await h.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        assert response.status_code == 200
        cited = response.json()["citations"]
        assert len(cited) == 1
        assert cited[0]["file_name"] == "published.pdf"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_deleted_file_cannot_be_retrieved_or_cited(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as h:
        token, workspace = await create_session(h.client)
        uploaded = (await upload(h.client, token)).json()
        file_id = uploaded["file_id"]
        scope = WorkspaceScope(workspace_id=workspace)
        record = await h.container.repository.get_file(scope, file_id)
        assert record is not None
        stored_path = Path(h.settings.data_dir) / "files" / record.storage_path
        assert stored_path.exists()

        deleted = await h.client.delete(f"/files/{file_id}", headers=auth(token))
        assert deleted.status_code == 204
        assert not stored_path.exists()
        assert await h.container.repository.get_file(scope, file_id) is None
        assert await h.container.store.count_published(scope) == 0

        missing = await h.client.get(f"/files/{file_id}", headers=auth(token))
        assert missing.status_code == 404
        asked = await h.client.post(
            "/ask", headers=auth(token), json={"question": "warranty?"}
        )
        assert asked.json()["insufficient_evidence"] is True
        assert asked.json()["abstention_reason"] == "no_evidence"
        assert asked.json()["citations"] == []

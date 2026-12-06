"""Integration tests: local Qdrant hybrid prefetch/RRF actually works and stays scoped."""

from __future__ import annotations

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from app.core.schemas import (
    Chunk,
    DocumentStatus,
    FileType,
    WorkspaceScope,
    utcnow,
)
from app.retrieval.store import QdrantStore


def chunk(
    chunk_id: str,
    *,
    workspace: str = "workspace_abc123",
    status: DocumentStatus = DocumentStatus.PUBLISHED,
    text: str,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        parent_id="p" * 40,
        file_id="file1",
        file_name="handbook.pdf",
        file_type=FileType.PDF,
        workspace_id=workspace,
        version=1,
        status=status,
        page=1,
        content_hash="c" * 40,
        text=text,
        created_at=utcnow(),
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_search_fuses_dense_and_sparse_and_filters_scope() -> None:
    client = AsyncQdrantClient(location=":memory:")
    store = QdrantStore(client, collection="chunks", rrf_k=60)
    try:
        await store.ensure_collection(4)
        chunks = [
            chunk("a" * 40, text="dense only match"),
            chunk("b" * 40, text="sparse only match"),
            chunk("c" * 40, workspace="workspace_other", text="other workspace"),
            chunk(
                "d" * 40,
                status=DocumentStatus.SUPERSEDED,
                text="old superseded version",
            ),
        ]
        # a matches dense, b matches sparse, c matches both but is another tenant,
        # d is in the right tenant but not published.
        dense_vectors = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ]
        sparse_vectors = [
            qm.SparseVector(indices=[99], values=[0.1]),
            qm.SparseVector(indices=[7], values=[1.0]),
            qm.SparseVector(indices=[7], values=[1.0]),
            qm.SparseVector(indices=[7], values=[1.0]),
        ]
        await store.upsert_chunks(chunks, dense_vectors, sparse_vectors)

        hits = await store.hybrid_search(
            WorkspaceScope(workspace_id="workspace_abc123"),
            dense_query=[1.0, 0.0, 0.0, 0.0],
            sparse_query=qm.SparseVector(indices=[7], values=[1.0]),
            limit=10,
            prefetch_limit=10,
        )
        ids = [chunk.chunk_id for chunk, _score in hits]
        assert "a" * 40 in ids  # dense prefetch contributed
        assert "b" * 40 in ids  # sparse prefetch contributed
        assert "c" * 40 not in ids  # workspace filter
        assert "d" * 40 not in ids  # published-only filter
        assert len(ids) == 2
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_status_transition_removes_document_from_search() -> None:
    client = AsyncQdrantClient(location=":memory:")
    store = QdrantStore(client, collection="chunks", rrf_k=60)
    scope = WorkspaceScope(workspace_id="workspace_abc123")
    try:
        await store.ensure_collection(4)
        await store.upsert_chunks(
            [chunk("a" * 40, text="published text")],
            [[1.0, 0.0, 0.0, 0.0]],
            [qm.SparseVector(indices=[7], values=[1.0])],
        )
        before = await store.hybrid_search(
            scope,
            dense_query=[1.0, 0.0, 0.0, 0.0],
            sparse_query=qm.SparseVector(indices=[7], values=[1.0]),
            limit=5,
            prefetch_limit=5,
        )
        assert len(before) == 1
        await store.set_file_version_status(
            scope, "file1", 1, DocumentStatus.SUPERSEDED
        )
        after = await store.hybrid_search(
            scope,
            dense_query=[1.0, 0.0, 0.0, 0.0],
            sparse_query=qm.SparseVector(indices=[7], values=[1.0]),
            limit=5,
            prefetch_limit=5,
        )
        assert after == []
    finally:
        await client.close()

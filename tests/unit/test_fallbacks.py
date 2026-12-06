from __future__ import annotations

import pytest

from app.core.schemas import Chunk, DocumentStatus, FileType, RetrievedChunk
from app.retrieval.reranker import rerank_or_first_stage
from app.triage.classifier import CheapLocalClassifier, FallbackClassifier


class _TimeoutReranker:
    async def rerank(self, query, candidates, *, top_k):  # type: ignore[no-untyped-def]
        raise TimeoutError("reranker timeout")


class _BoomReranker:
    async def rerank(self, query, candidates, *, top_k):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")


def _candidate(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            parent_id="parent_0001",
            file_id="file_0001",
            file_name="doc.pdf",
            file_type=FileType.PDF,
            workspace_id="ws_12345678",
            version=1,
            status=DocumentStatus.PUBLISHED,
            page=1,
            content_hash="hash12345",
            text=f"text {chunk_id}",
        ),
        score=score,
        source="hybrid",
    )


@pytest.mark.asyncio
async def test_reranker_timeout_degrades_to_first_stage() -> None:
    candidates = [_candidate("chunk_0001", 0.9), _candidate("chunk_0002", 0.8)]
    ranked, degraded = await rerank_or_first_stage(
        _TimeoutReranker(), "q", candidates, top_k=2, enabled=True
    )
    assert [c.chunk.chunk_id for c in ranked] == ["chunk_0001", "chunk_0002"]
    assert degraded == ['reranker_fallback']


@pytest.mark.asyncio
async def test_reranker_error_degrades_to_first_stage() -> None:
    candidates = [_candidate("chunk_0001", 0.9)]
    ranked, degraded = await rerank_or_first_stage(
        _BoomReranker(), "q", candidates, top_k=1, enabled=True
    )
    assert ranked[0].chunk.chunk_id == "chunk_0001"
    assert degraded == ['reranker_fallback']


class _TimeoutClassifier:
    async def classify(self, question: str):  # type: ignore[no-untyped-def]
        raise TimeoutError("triage timeout")


@pytest.mark.asyncio
async def test_triage_timeout_falls_back_safely() -> None:
    result = await FallbackClassifier(_TimeoutClassifier()).classify("What is the warranty?")
    assert result.reason == "triage-outage-fallback"
    # outage fallback still provides safe read-only metadata
    assert result.strategy in {"read_only_search", "read_only_search_expanded"}


@pytest.mark.asyncio
async def test_cheap_classifier_handles_emptyish_input() -> None:
    result = await CheapLocalClassifier().classify("ok")
    assert 0.0 <= result.injection_score <= 1.0
    assert 0.0 <= result.in_scope_score <= 1.0

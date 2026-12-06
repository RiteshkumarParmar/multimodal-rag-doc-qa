"""Unit tests: abstention and reranker fallback are fail-closed."""

from __future__ import annotations

import pytest

from app.core.schemas import Chunk, FileType, RetrievedChunk, utcnow
from app.generation.abstention import all_low_confidence, weak_evidence
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.reranker import rerank_or_first_stage


def item(chunk_id: str, score: float, *, source: str = "hybrid", ocr: float | None = None):
    chunk = Chunk(
        chunk_id=chunk_id,
        file_id="f",
        file_name="f.pdf",
        file_type=FileType.PDF,
        workspace_id="workspace_abc123",
        version=1,
        page=1,
        content_hash="c" * 40,
        text=f"text {chunk_id}",
        ocr_confidence=ocr,
        created_at=utcnow(),
    )
    return RetrievedChunk(chunk=chunk, score=score, source=source)  # type: ignore[arg-type]


def test_no_evidence_is_weak() -> None:
    assert weak_evidence([], min_score=0.2)


def test_raw_rrf_scores_are_not_thresholded() -> None:
    # RRF scores are small by design; thresholding them would abstain on everything.
    assert not weak_evidence([item("a" * 40, 0.016)], min_score=0.2)


def test_reranked_scores_below_threshold_are_weak() -> None:
    assert weak_evidence([item("a" * 40, 0.1, source="reranked")], min_score=0.2)


def test_all_cited_low_confidence_detected() -> None:
    evidence = [item("a" * 40, 1.0, ocr=0.2), item("b" * 40, 1.0, ocr=0.9)]
    assert all_low_confidence(
        evidence, ["a" * 40], ocr_threshold=0.6, asr_threshold=0.5
    )
    assert not all_low_confidence(
        evidence, ["a" * 40, "b" * 40], ocr_threshold=0.6, asr_threshold=0.5
    )


class BrokenReranker:
    async def rerank(self, query, documents, *, top_k):  # type: ignore[no-untyped-def]
        raise TimeoutError("timed out")


@pytest.mark.asyncio
async def test_reranker_failure_returns_first_stage_order() -> None:
    docs = [item("a" * 40, 0.5), item("b" * 40, 0.4)]
    result, degraded = await rerank_or_first_stage(
        BrokenReranker(), "q", docs, top_k=1, enabled=True
    )
    assert result == docs[:1]
    assert degraded == ["reranker_fallback"]


def test_rrf_fuses_and_deduplicates() -> None:
    fused = reciprocal_rank_fusion(
        [[item("a" * 40, 1.0), item("b" * 40, 0.5)], [item("b" * 40, 0.9)]],
        k=60,
    )
    assert [entry.chunk.chunk_id for entry in fused] == ["b" * 40, "a" * 40]
    assert fused[0].source == "rewrite"

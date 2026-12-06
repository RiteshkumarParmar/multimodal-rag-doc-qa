from __future__ import annotations

import pytest

from app.config import Settings
from app.core.schemas import Chunk, Claim, DocumentStatus, FileType, RetrievedChunk, SupportAnswer
from app.generation.answer import AnswerGenerator


class _FakeLLM:
    async def invoke(self, schema, *, system: str, user: str):  # type: ignore[no-untyped-def]
        # Return an answer citing the provided evidence id.
        return SupportAnswer(
            answer="The transcript says the warranty is two years.",
            claims=[Claim(text="Warranty is two years.", source_chunk_ids=["chunk_0001"])],
            outcome="answered",
        )


def _chunk(*, ocr: float | None = None, asr: float | None = None) -> Chunk:
    return Chunk(
        chunk_id="chunk_0001",
        parent_id="parent_0001",
        file_id="file_0001",
        file_name="lecture.mp4",
        file_type=FileType.VIDEO,
        workspace_id="ws_12345678",
        version=1,
        status=DocumentStatus.PUBLISHED,
        start_s=10.0,
        end_s=20.0,
        ocr_confidence=ocr,
        asr_confidence=asr,
        content_hash="hash12345",
        text="warranty is two years",
    )


@pytest.mark.asyncio
async def test_low_confidence_transcript_is_flagged_not_silently_trusted() -> None:
    settings = Settings()
    settings.enable_claim_check = False
    settings.enable_risky_claim_block = False
    generator = AnswerGenerator(llm=_FakeLLM(), claim_checker=None, settings=settings)

    evidence = [
        RetrievedChunk(chunk=_chunk(asr=0.2), score=0.9, source="reranked")
    ]
    result = await generator.generate("What is the warranty?", evidence)

    # All cited sources are low-confidence ASR: the system must not silently trust them.
    assert result.insufficient_evidence is True
    assert result.abstention_reason == "cited_sources_low_confidence"
    assert result.answer == "not enough information"
    assert result.citations == []
    assert "chunk_0001" in result.low_confidence_sources


@pytest.mark.asyncio
async def test_partial_low_confidence_evidence_is_reported() -> None:
    settings = Settings()
    settings.enable_claim_check = False
    settings.enable_risky_claim_block = False
    generator = AnswerGenerator(llm=_FakeLLM(), claim_checker=None, settings=settings)

    good = _chunk(asr=0.99)
    bad = _chunk(asr=0.2).model_copy(update={"chunk_id": "chunk_0002", "content_hash": "hash99999"})
    evidence = [
        RetrievedChunk(chunk=good, score=0.9, source="reranked"),
        RetrievedChunk(chunk=bad, score=0.8, source="reranked"),
    ]

    # LLM cites only the good chunk (c1).
    result = await generator.generate("What is the warranty?", evidence)

    assert result.insufficient_evidence is False
    assert result.citations[0].chunk_id == "chunk_0001"
    # Low-confidence evidence is still surfaced to the caller/UI.
    assert "chunk_0002" in result.low_confidence_sources
    # The cited source is not low-confidence, so no transcript-unclear note is appended.
    assert "unclear" not in result.answer.lower()


@pytest.mark.asyncio
async def test_cited_low_confidence_transcript_adds_unclear_note() -> None:
    settings = Settings()
    settings.enable_claim_check = False
    settings.enable_risky_claim_block = False

    class _CiteMixedLLM:
        async def invoke(self, schema, *, system: str, user: str):  # type: ignore[no-untyped-def]
            return SupportAnswer(
                answer="The transcript says the warranty is two years.",
                claims=[
                    Claim(
                        text="Warranty is two years.",
                        source_chunk_ids=["chunk_0001", "chunk_0002"],
                    )
                ],
                outcome="answered",
            )

    generator = AnswerGenerator(llm=_CiteMixedLLM(), claim_checker=None, settings=settings)
    good = _chunk(asr=0.99)
    bad = _chunk(asr=0.2).model_copy(update={"chunk_id": "chunk_0002", "content_hash": "hash99999"})
    evidence = [
        RetrievedChunk(chunk=good, score=0.9, source="reranked"),
        RetrievedChunk(chunk=bad, score=0.8, source="reranked"),
    ]

    result = await generator.generate("What is the warranty?", evidence)

    # Not all cited sources are low-confidence, so answer is allowed but flagged.
    assert result.insufficient_evidence is False
    assert {c.chunk_id for c in result.citations} == {"chunk_0001", "chunk_0002"}
    assert "unclear" in result.answer.lower()
    assert "chunk_0002" in result.low_confidence_sources

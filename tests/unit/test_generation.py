"""Unit tests: generator abstains safely for every weak path."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.core.errors import GenerationError
from app.core.schemas import Chunk, FileType, RetrievedChunk, utcnow
from app.generation.answer import INSUFFICIENT, LOW_CONFIDENCE_NOTE, AnswerGenerator
from tests.fakes import FakeClaimChecker, FakeLLM


def settings(tmp_path: Path, **overrides) -> Settings:  # type: ignore[no-untyped-def]
    return Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "db.sqlite3",
        enable_claim_check=True,
        min_evidence_score=0.15,
        ocr_low_confidence=0.6,
        asr_low_confidence=0.55,
        **overrides,
    )


def evidence(
    chunk_id: str,
    *,
    ocr: float | None = None,
    source: str = "reranked",
    score: float = 0.9,
) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        file_id="file1",
        file_name="handbook.pdf",
        file_type=FileType.PDF,
        workspace_id="workspace_abc123",
        version=1,
        page=2,
        content_hash="c" * 40,
        text="the warranty is two years",
        ocr_confidence=ocr,
        created_at=utcnow(),
    )
    return RetrievedChunk(chunk=chunk, score=score, source=source)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_no_evidence_abstains_without_llm_call(tmp_path: Path) -> None:
    llm = FakeLLM()
    generator = AnswerGenerator(
        llm=llm, claim_checker=FakeClaimChecker(), settings=settings(tmp_path)
    )
    result = await generator.generate("q", [])
    assert result.insufficient_evidence
    assert result.answer == INSUFFICIENT
    assert result.abstention_reason == "no_evidence"
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_invalid_citation_abstains_and_returns_no_citations(tmp_path: Path) -> None:
    llm = FakeLLM(citations=["f" * 40])
    generator = AnswerGenerator(
        llm=llm, claim_checker=FakeClaimChecker(), settings=settings(tmp_path)
    )
    result = await generator.generate("q", [evidence("a" * 40)])
    assert result.insufficient_evidence
    assert result.abstention_reason == "invalid_citation"
    assert result.citations == []


@pytest.mark.asyncio
async def test_unsupported_claim_abstains(tmp_path: Path) -> None:
    generator = AnswerGenerator(
        llm=FakeLLM(),
        claim_checker=FakeClaimChecker(supported=False),
        settings=settings(tmp_path),
    )
    result = await generator.generate("q", [evidence("a" * 40)])
    assert result.abstention_reason == "unsupported_claim"
    assert result.citations == []


@pytest.mark.asyncio
async def test_cited_low_confidence_only_abstains(tmp_path: Path) -> None:
    generator = AnswerGenerator(
        llm=FakeLLM(), claim_checker=FakeClaimChecker(), settings=settings(tmp_path)
    )
    result = await generator.generate("q", [evidence("a" * 40, ocr=0.2)])
    assert result.abstention_reason == "cited_sources_low_confidence"


@pytest.mark.asyncio
async def test_mixed_confidence_flags_answer(tmp_path: Path) -> None:
    generator = AnswerGenerator(
        llm=FakeLLM(citations=["a" * 40, "b" * 40]),
        claim_checker=FakeClaimChecker(),
        settings=settings(tmp_path),
    )
    result = await generator.generate(
        "q", [evidence("a" * 40, ocr=0.2), evidence("b" * 40, ocr=0.9)]
    )
    assert not result.insufficient_evidence
    assert LOW_CONFIDENCE_NOTE in result.answer
    assert result.citations[0].low_confidence


@pytest.mark.asyncio
async def test_llm_failure_is_explicit(tmp_path: Path) -> None:
    generator = AnswerGenerator(
        llm=FakeLLM(fail=True),
        claim_checker=FakeClaimChecker(),
        settings=settings(tmp_path),
    )
    with pytest.raises(GenerationError):
        await generator.generate("q", [evidence("a" * 40)])


@pytest.mark.asyncio
async def test_claim_checker_failure_is_explicit(tmp_path: Path) -> None:
    generator = AnswerGenerator(
        llm=FakeLLM(),
        claim_checker=FakeClaimChecker(fail=True),
        settings=settings(tmp_path),
    )
    with pytest.raises(GenerationError):
        await generator.generate("q", [evidence("a" * 40)])

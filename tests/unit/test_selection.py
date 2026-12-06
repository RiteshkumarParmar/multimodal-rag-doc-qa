"""Unit tests: context selection dedupe, per-file cap and budgets."""

from __future__ import annotations

from app.core.schemas import Chunk, FileType, RetrievedChunk
from app.retrieval.selection import normalised_text_hash, select_evidence


def evidence(
    chunk_id: str,
    *,
    file_id: str = "file1",
    text: str = "warranty is two years",
    score: float = 0.9,
) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        file_id=file_id,
        file_name=f"{file_id}.pdf",
        file_type=FileType.PDF,
        workspace_id="workspace_abc123",
        version=1,
        page=1,
        content_hash=normalised_text_hash(text),
        text=text,
    )
    return RetrievedChunk(chunk=chunk, score=score, source="reranked")


def test_chunk_id_and_normalised_text_dedupe() -> None:
    candidates = [
        evidence("a" * 40, text="Warranty is two years."),
        evidence("a" * 40, text="Warranty is two years."),
        evidence("b" * 40, text="  warranty   IS two years. "),
        evidence("c" * 40, text="Different sentence."),
    ]
    selected = select_evidence(
        candidates, max_context_chars=1000, top_k=10, max_chunks_per_file=10
    )
    assert [item.chunk.chunk_id for item in selected] == ["a" * 40, "c" * 40]


def test_per_file_cap_is_enforced() -> None:
    candidates = [
        evidence("a" * 40, file_id="file1", text="one"),
        evidence("b" * 40, file_id="file1", text="two"),
        evidence("c" * 40, file_id="file1", text="three"),
        evidence("d" * 40, file_id="file2", text="four"),
    ]
    selected = select_evidence(
        candidates,
        max_context_chars=1000,
        top_k=10,
        max_chunks_per_file=2,
    )
    assert [item.chunk.chunk_id for item in selected] == ["a" * 40, "b" * 40, "d" * 40]


def test_token_budget_stops_selection() -> None:
    long_text = "x" * 400
    candidates = [
        evidence("a" * 40, text=long_text),
        evidence("b" * 40, text=long_text, file_id="file2"),
    ]
    selected = select_evidence(
        candidates,
        max_context_chars=10_000,
        max_context_tokens=150,
        top_k=10,
        max_chunks_per_file=10,
    )
    assert [item.chunk.chunk_id for item in selected] == ["a" * 40]

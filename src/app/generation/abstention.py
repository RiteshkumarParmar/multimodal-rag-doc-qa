"""Abstention policy. Weak or unvalidated evidence never becomes an answer."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.schemas import RetrievedChunk


@dataclass(frozen=True)
class AbstentionDecision:
    abstain: bool
    reason: str | None = None


def weak_evidence(
    evidence: list[RetrievedChunk],
    *,
    min_score: float,
) -> bool:
    """Reranker scores are calibrated enough to threshold; raw RRF scores are not."""

    if not evidence:
        return True
    reranked = [item for item in evidence if item.source == "reranked"]
    if reranked and all(item.score < min_score for item in reranked):
        return True
    return False


def all_low_confidence(
    evidence: list[RetrievedChunk],
    cited_ids: list[str],
    *,
    ocr_threshold: float,
    asr_threshold: float,
) -> bool:
    cited = [item for item in evidence if item.chunk.chunk_id in set(cited_ids)]
    if not cited:
        return False
    return all(
        item.chunk.is_low_confidence(ocr_threshold, asr_threshold) for item in cited
    )


def low_confidence_sources(
    evidence: list[RetrievedChunk],
    *,
    ocr_threshold: float,
    asr_threshold: float,
) -> list[str]:
    return [
        item.chunk.chunk_id
        for item in evidence
        if item.chunk.is_low_confidence(ocr_threshold, asr_threshold)
    ]

"""Answer generation with citation validation, claim checking and safe abstention."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.config import Settings
from app.core.errors import GenerationError
from app.core.llm import StructuredLLM
from app.core.schemas import (
    Citation,
    RetrievedChunk,
    SupportAnswer,
    format_citation,
)
from app.generation.abstention import (
    AbstentionDecision,
    all_low_confidence,
    low_confidence_sources,
    weak_evidence,
)
from app.generation.citation_validator import validate_citations
from app.generation.claim_check import ClaimChecker
from app.generation.prompts import SYSTEM_PROMPT, build_answer_prompt
from app.generation.risky_claims import find_unsupported_risky_claims
from app.security.injection import detect_injection

logger = logging.getLogger(__name__)

INSUFFICIENT = "not enough information"
LOW_CONFIDENCE_NOTE = (
    "Note: at least one cited source has low OCR/ASR confidence (the transcript or "
    "OCR text may be unclear); verify it against the original file."
)


@dataclass
class GenerationResult:
    answer: str
    insufficient_evidence: bool
    citations: list[Citation] = field(default_factory=list)
    abstention_reason: str | None = None
    low_confidence_sources: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)


def _abstain(reason: str, evidence: list[RetrievedChunk], *, low: list[str]) -> GenerationResult:
    return GenerationResult(
        answer=INSUFFICIENT,
        insufficient_evidence=True,
        citations=[],
        abstention_reason=reason,
        low_confidence_sources=low,
    )


def _citation_from_chunk(chunk, *, low_confidence: bool) -> Citation:  # type: ignore[no-untyped-def]
    location = chunk.location_label()
    return Citation(
        chunk_id=chunk.chunk_id,
        file_id=chunk.file_id,
        file_name=chunk.file_name,
        file_type=chunk.file_type,
        location=location,
        label=format_citation(
            file_name=chunk.file_name,
            file_type=chunk.file_type,
            page=chunk.page,
            section_path=chunk.section_path,
            location=location,
        ),
        page=chunk.page,
        start_s=chunk.start_s,
        end_s=chunk.end_s,
        section_path=chunk.section_path,
        bbox=chunk.bbox,
        low_confidence=low_confidence,
        excerpt=chunk.text[:240],
    )


class AnswerGenerator:
    def __init__(
        self,
        *,
        llm: StructuredLLM | None,
        claim_checker: ClaimChecker | None,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._claim_checker = claim_checker
        self._settings = settings

    async def generate(
        self,
        question: str,
        evidence: list[RetrievedChunk],
    ) -> GenerationResult:
        low = low_confidence_sources(
            evidence,
            ocr_threshold=self._settings.ocr_low_confidence,
            asr_threshold=self._settings.asr_low_confidence,
        )
        if not evidence:
            return _abstain("no_evidence", evidence, low=low)
        if weak_evidence(evidence, min_score=self._settings.min_evidence_score):
            return _abstain("weak_evidence", evidence, low=low)
        if self._llm is None:
            raise GenerationError("language model is not configured")

        if detect_injection(question):
            logger.info("instruction-like text detected in question")

        user_prompt = build_answer_prompt(
            question,
            evidence,
            low_ocr=self._settings.ocr_low_confidence,
            low_asr=self._settings.asr_low_confidence,
        )
        try:
            draft = await self._llm.invoke(
                SupportAnswer, system=SYSTEM_PROMPT, user=user_prompt
            )
        except Exception as exc:
            logger.warning("answer generation failed", extra={"error_type": type(exc).__name__})
            raise GenerationError("answer generation failed") from exc

        if draft.outcome == "abstained":
            return _abstain("model_reported_insufficient", evidence, low=low)
        if not draft.answer.strip():
            return _abstain("empty_answer", evidence, low=low)

        cited_ids = [
            chunk_id
            for claim in draft.claims
            for chunk_id in claim.source_chunk_ids
        ]
        evidence_ids = {item.chunk.chunk_id for item in evidence}
        validation = validate_citations(cited_ids, evidence_ids)
        if validation.invalid_ids:
            logger.warning(
                "invalid citation ids rejected",
                extra={"invalid_count": len(validation.invalid_ids)},
            )
            return _abstain("invalid_citation", evidence, low=low)
        if not validation.valid_ids:
            return _abstain("missing_citation", evidence, low=low)

        if all_low_confidence(
            evidence,
            validation.valid_ids,
            ocr_threshold=self._settings.ocr_low_confidence,
            asr_threshold=self._settings.asr_low_confidence,
        ):
            return _abstain("cited_sources_low_confidence", evidence, low=low)

        if self._settings.enable_risky_claim_block:
            risky = find_unsupported_risky_claims(draft.answer, evidence)
            if risky:
                logger.warning(
                    "unsupported risky claim blocked",
                    extra={"claim_count": len(risky)},
                )
                return _abstain("unsupported_risky_claim", evidence, low=low)

        if self._settings.enable_claim_check:
            if self._claim_checker is None:
                raise GenerationError("claim checker is not configured")
            try:
                check = await self._claim_checker.check(
                    question=question,
                    answer=draft.answer,
                    evidence=evidence,
                )
            except Exception as exc:
                logger.warning(
                    "claim check failed", extra={"error_type": type(exc).__name__}
                )
                raise GenerationError("claim verification failed") from exc
            if not check.supported:
                return _abstain("unsupported_claim", evidence, low=low)

        by_id = {item.chunk.chunk_id: item.chunk for item in evidence}
        low_set = set(low)
        citations = [
            _citation_from_chunk(
                by_id[chunk_id],
                low_confidence=chunk_id in low_set,
            )
            for chunk_id in validation.valid_ids
        ]
        answer = draft.answer.strip()
        result_low = [cid for cid in validation.valid_ids if cid in low_set]
        if result_low:
            answer = f"{answer}\n\n{LOW_CONFIDENCE_NOTE}"
        return GenerationResult(
            answer=answer,
            insufficient_evidence=False,
            citations=citations,
            abstention_reason=None,
            low_confidence_sources=low,
        )


def abstention_text(decision: AbstentionDecision) -> str:
    return INSUFFICIENT if decision.abstain else ""

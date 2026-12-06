"""Question answering endpoint. Scope comes only from the server session."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, Request

from app.api.dependencies import ContainerDep, ScopeDep
from app.core.errors import NotFoundError
from app.core.schemas import AnswerResponse, AskRequest
from app.generation.abstention import low_confidence_sources
from app.retrieval.reranker import rerank_or_first_stage
from app.retrieval.selection import attach_parent_context, select_evidence
from app.triage.policy import apply_policy, safe_default

router = APIRouter(tags=["ask"])
logger = logging.getLogger(__name__)


@router.post("/ask", response_model=AnswerResponse)
async def ask(
    request: Request,
    body: AskRequest,
    container: ContainerDep,
    scope: ScopeDep,
) -> AnswerResponse:
    started = time.perf_counter()
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex)

    if body.file_ids:
        for file_id in body.file_ids:
            if await container.repository.get_file(scope, file_id) is None:
                raise NotFoundError("one or more files were not found")

    settings = container.settings
    triage_started = time.perf_counter()
    try:
        triage = await container.classifier.classify(body.question)
        if settings.enable_triage:
            policy = apply_policy(
                triage,
                base_top_k=settings.top_k,
                max_top_k=20,
                injection_block=settings.triage_injection_block,
                out_of_scope=settings.triage_out_of_scope,
                low_confidence=settings.triage_low_confidence,
            )
        else:
            policy = safe_default(settings.top_k)
    except Exception:
        triage = None
        policy = safe_default(settings.top_k)
    triage_ms = int((time.perf_counter() - triage_started) * 1000)

    if policy.action == "block_injection":
        logger.info(
            "triage blocked",
            extra={
                "request_id": request_id,
                "stage_ms": {"triage": triage_ms},
                "action": policy.action,
            },
        )
        return AnswerResponse(
            answer=policy.message or "Request blocked.",
            insufficient_evidence=True,
            citations=[],
            evidence_ids=[],
            abstention_reason="blocked_injection",
            low_confidence_sources=[],
            degraded=[],
            latency_ms=int((time.perf_counter() - started) * 1000),
            request_id=request_id,
        )
    if policy.action == "decline_out_of_scope":
        return AnswerResponse(
            answer=policy.message or "Out of scope.",
            insufficient_evidence=True,
            citations=[],
            evidence_ids=[],
            abstention_reason="out_of_scope",
            low_confidence_sources=[],
            degraded=[],
            latency_ms=int((time.perf_counter() - started) * 1000),
            request_id=request_id,
        )
    if policy.action == "clarify":
        return AnswerResponse(
            answer=policy.message or "Please clarify your question.",
            insufficient_evidence=True,
            citations=[],
            evidence_ids=[],
            abstention_reason="needs_clarification",
            low_confidence_sources=[],
            degraded=[],
            latency_ms=int((time.perf_counter() - started) * 1000),
            request_id=request_id,
        )

    requested_top_k = body.top_k or policy.top_k
    top_k = max(1, min(requested_top_k, 20))

    retrieve_started = time.perf_counter()
    try:
        outcome = await container.retriever.retrieve(
            body.question,
            scope,
            top_k=top_k,
            file_ids=body.file_ids,
        )
    except Exception as exc:
        from app.core.errors import ScopeError
        if isinstance(exc, ScopeError):
            raise
        logger.warning("retrieval failed; degrading safely", extra={"request_id": request_id})
        return AnswerResponse(
            answer="not enough information",
            insufficient_evidence=True,
            citations=[],
            evidence_ids=[],
            abstention_reason="retrieval_error",
            low_confidence_sources=[],
            degraded=["retrieval_error"],
            latency_ms=int((time.perf_counter() - started) * 1000),
            request_id=request_id,
        )
    retrieve_ms = int((time.perf_counter() - retrieve_started) * 1000)

    rerank_started = time.perf_counter()
    candidates, reranker_degraded = await rerank_or_first_stage(
        container.reranker,
        body.question,
        outcome.candidates,
        top_k=top_k,
        enabled=settings.enable_reranker,
    )
    rerank_ms = int((time.perf_counter() - rerank_started) * 1000)

    evidence = select_evidence(
        candidates,
        max_context_chars=settings.max_context_chars,
        max_context_tokens=settings.max_context_tokens,
        max_chunks_per_file=settings.max_chunks_per_file,
        top_k=top_k,
    )
    parent_ids = [item.chunk.parent_id for item in evidence if item.chunk.parent_id is not None]
    parents = await container.parents.get_parents(scope, parent_ids)
    evidence = attach_parent_context(evidence, parents, max_chars=2000)
    selected_ids = [item.chunk.chunk_id for item in evidence]

    generate_started = time.perf_counter()
    try:
        generated = await container.answerer.generate(body.question, evidence)
    except Exception as exc:
        from app.core.errors import AppError
        if isinstance(exc, AppError):
            raise
        logger.warning(
            "generation failed; degrading safely", extra={"request_id": request_id}
        )
        return AnswerResponse(
            answer="not enough information",
            insufficient_evidence=True,
            citations=[],
            evidence_ids=selected_ids,
            abstention_reason="generation_error",
            low_confidence_sources=[],
            degraded=[*outcome.degraded, *reranker_degraded, "generation_error"],
            latency_ms=int((time.perf_counter() - started) * 1000),
            request_id=request_id,
        )
    generate_ms = int((time.perf_counter() - generate_started) * 1000)

    degraded = [*outcome.degraded, *reranker_degraded, *generated.degraded]
    low = low_confidence_sources(
        evidence,
        ocr_threshold=settings.ocr_low_confidence,
        asr_threshold=settings.asr_low_confidence,
    )

    logger.info(
        "ask completed",
        extra={
            "request_id": request_id,
            "retrieved_ids": [item.chunk.chunk_id for item in outcome.candidates],
            "reranked_ids": [item.chunk.chunk_id for item in candidates],
            "selected_ids": selected_ids,
            "stage_ms": {
                "triage": triage_ms,
                "retrieve": retrieve_ms,
                "rerank": rerank_ms,
                "generate": generate_ms,
                "total": int((time.perf_counter() - started) * 1000),
            },
        },
    )

    return AnswerResponse(
        answer=generated.answer,
        insufficient_evidence=generated.insufficient_evidence,
        citations=generated.citations,
        evidence_ids=selected_ids,
        abstention_reason=generated.abstention_reason,
        low_confidence_sources=low,
        degraded=degraded,
        latency_ms=int((time.perf_counter() - started) * 1000),
        request_id=request_id,
    )

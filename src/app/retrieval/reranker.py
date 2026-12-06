"""Reranker interface. Any timeout/error degrades to first-stage order."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from app.core.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    async def rerank(
        self,
        query: str,
        documents: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """BAAI/bge-reranker-base via sentence-transformers, run in a thread."""

    def __init__(self, model_name: str, timeout_s: float = 8.0) -> None:
        self._model_name = model_name
        self._timeout_s = timeout_s
        self._model = None

    def _get_model(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return self._model

    def _score_sync(self, query: str, texts: list[str]) -> list[float]:
        scores = self._get_model().predict([(query, text) for text in texts])
        return [float(score) for score in scores]

    async def rerank(
        self,
        query: str,
        documents: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not documents:
            return []
        try:
            scores = await asyncio.wait_for(
                asyncio.to_thread(
                    self._score_sync,
                    query,
                    [doc.chunk.text for doc in documents],
                ),
                timeout=self._timeout_s,
            )
        except Exception as exc:
            logger.warning(
                "reranker degraded",
                extra={"error_type": type(exc).__name__, "candidate_count": len(documents)},
            )
            return documents[:top_k]
        ranked = sorted(
            zip(documents, scores, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
        result: list[RetrievedChunk] = []
        for doc, score in ranked[:top_k]:
            updated = doc.model_copy(
                update={
                    "score": float(score),
                    "first_stage_score": doc.first_stage_score
                    if doc.first_stage_score is not None
                    else doc.score,
                    "source": "reranked",
                }
            )
            result.append(updated)
        return result


async def rerank_or_first_stage(
    reranker: Reranker | None,
    query: str,
    documents: list[RetrievedChunk],
    *,
    top_k: int,
    enabled: bool,
) -> tuple[list[RetrievedChunk], list[str]]:
    """Returns candidates and degradation markers; never raises for reranker failure."""

    if not enabled or reranker is None or not documents:
        return documents[:top_k], []
    try:
        return await reranker.rerank(query, documents, top_k=top_k), []
    except Exception as exc:
        logger.warning("reranker wrapper degraded", extra={"error_type": type(exc).__name__})
        return documents[:top_k], ["reranker_fallback"]

"""Hybrid retrieval orchestration: dense+sparse prefetch, RRF, optional multi-query."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field

from app.core.schemas import RetrievedChunk, WorkspaceScope
from app.retrieval.embeddings import Embedder
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.sparse import SparseEncoder
from app.retrieval.store import QdrantStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievalOutcome:
    candidates: list[RetrievedChunk] = field(default_factory=list)
    queries_used: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievedChunk]],
    *,
    k: int = 60,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """Plain-code RRF over already-scoped result lists."""

    scores: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    first_seen_order: dict[str, int] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            chunk_id = item.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(chunk_id, item)
            first_seen_order.setdefault(chunk_id, len(first_seen_order))
    ordered = sorted(
        scores,
        key=lambda cid: (scores[cid], -first_seen_order[cid]),
        reverse=True,
    )
    fused: list[RetrievedChunk] = []
    for chunk_id in ordered:
        item = by_id[chunk_id]
        fused.append(
            item.model_copy(
                update={
                    "score": scores[chunk_id],
                    "first_stage_score": item.score,
                    "source": "rewrite" if len(result_lists) > 1 else "hybrid",
                }
            )
        )
    return fused[:limit] if limit else fused


def split_multi_part_question(question: str) -> list[str]:
    """Deterministic coverage helper: split obvious multi-part questions."""
    parts = [p.strip(" -\t") for p in re.split(r"\?|;|\n|\band\b|\balso\b", question) if p.strip()]
    # Keep meaningful parts; avoid exploding short fragments.
    cleaned: list[str] = []
    for part in parts:
        words = part.split()
        if len(words) < 3:
            continue
        if part.lower() == question.lower().strip().rstrip("?"):
            continue
        cleaned.append(part.rstrip("?") + "?")
    # Deduplicate while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for p in cleaned:
        key = p.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out[:3]


class HybridRetriever:
    def __init__(
        self,
        *,
        embedder: Embedder,
        sparse_encoder: SparseEncoder,
        store: QdrantStore,
        rewriter: QueryRewriter | None = None,
        rrf_k: int = 60,
        prefetch_k: int = 40,
        enable_multi_query: bool = False,
        enable_coverage_check: bool = False,
    ) -> None:
        self._embedder = embedder
        self._sparse = sparse_encoder
        self._store = store
        self._rewriter = rewriter
        self._rrf_k = rrf_k
        self._prefetch_k = prefetch_k
        self._enable_multi_query = enable_multi_query
        self._enable_coverage_check = enable_coverage_check

    async def _search_one(
        self,
        query: str,
        scope: WorkspaceScope,
        *,
        limit: int,
        file_ids: list[str] | None,
    ) -> list[RetrievedChunk]:
        dense, sparse = await asyncio.gather(
            self._embedder.embed_query(query),
            self._sparse.encode_query(query),
        )
        hits = await self._store.hybrid_search(
            scope,
            dense_query=dense,
            sparse_query=sparse,
            limit=limit,
            prefetch_limit=max(self._prefetch_k, limit),
            file_ids=file_ids,
        )
        return [
            RetrievedChunk(chunk=chunk, score=score, first_stage_score=score, source="hybrid")
            for chunk, score in hits
        ]

    async def retrieve(
        self,
        question: str,
        scope: WorkspaceScope,
        *,
        top_k: int,
        file_ids: list[str] | None = None,
    ) -> RetrievalOutcome:
        degraded: list[str] = []
        queries = [question]
        # Query rewriting / multi-query variants (flag-controlled).
        if self._enable_multi_query and self._rewriter is not None:
            variants = await self._rewriter.rewrite(question)
            for v in variants:
                if v not in queries:
                    queries.append(v)
        # Coverage check for multi-part questions (retrieval-only sub-questions).
        if self._enable_coverage_check:
            for part in split_multi_part_question(question):
                if part not in queries:
                    queries.append(part)
        try:
            lists = await asyncio.gather(
                *(
                    self._search_one(query, scope, limit=top_k, file_ids=file_ids)
                    for query in queries
                )
            )
        except Exception:
            logger.warning("hybrid retrieval failed", extra={"query_count": len(queries)})
            raise
        if len(lists) == 1:
            candidates = lists[0]
        else:
            candidates = reciprocal_rank_fusion(lists, k=self._rrf_k, limit=top_k)
            if not candidates:
                degraded.append("query_rewrite_empty")
        return RetrievalOutcome(
            candidates=candidates[:top_k],
            queries_used=queries,
            degraded=degraded,
        )

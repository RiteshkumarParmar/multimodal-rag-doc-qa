"""Shared in-process retrieval harness for retrieval and answer evaluation.

The harness indexes the deterministic fictional corpus directly from
``evals.synthetic_corpus`` rather than round-tripping generated PDF/DOCX bytes.
That keeps labelled child chunk ids identical to the ids produced by the real
``Chunker`` and is documented as a limitation in ``docs/EVALUATION.md``.

Two indexes are built in one in-memory Qdrant client:

* ``children``: real parent/child bundles; child text is searchable.
* ``parents``: a flat index that treats each parent/context unit as one search
  document. This is the honest "parent-child off" comparison: both sides are
  scored at the parent level, only the indexing strategy differs.

Draft and superseded documents are indexed too, so the mandatory
``status=published`` filter is exercised rather than assumed.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.core.schemas import (
    Chunk,
    ParentChunk,
    RetrievedChunk,
    WorkspaceScope,
)
from app.ingestion.chunking import Chunker, content_hash
from app.retrieval.embeddings import Embedder, OpenAIEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.selection import select_evidence
from app.retrieval.sparse import FastEmbedBM25, SparseEncoder
from app.retrieval.store import QdrantStore
from evals.offline_backends import HashingEmbedder, HashingSparse, LexicalReranker
from evals.synthetic_corpus import (
    EVAL_WORKSPACE,
    SyntheticDocument,
    build_corpus,
    to_units,
)

CHILD_COLLECTION = "eval_children"
PARENT_COLLECTION = "eval_parents"

VARIANT_ORDER = (
    "dense",
    "sparse",
    "hybrid",
    "hybrid_rerank",
    "parent_child_on",
    "parent_child_off",
)

VARIANT_LEVEL = {
    "dense": "child",
    "sparse": "child",
    "hybrid": "child",
    "hybrid_rerank": "child",
    "parent_child_on": "parent",
    "parent_child_off": "parent",
}

VARIANT_DESCRIPTION = {
    "dense": "dense-only child search",
    "sparse": "sparse-only child search",
    "hybrid": "dense + sparse with RRF, child search",
    "hybrid_rerank": "hybrid RRF candidates re-scored by a deterministic lexical reranker",
    "parent_child_on": "hybrid child search mapped up to parent/context units",
    "parent_child_off": "hybrid search over a flat parent/context index",
}


@dataclass(frozen=True)
class Case:
    case_id: str
    question: str
    relevant_ids: tuple[str, ...]
    relevance: dict[str, int]
    file_type: str
    answerable: bool
    category: str
    source: str
    dataset_version: str


@dataclass(frozen=True)
class VariantRun:
    case_id: str
    variant: str
    level: str
    candidate_ids: tuple[str, ...]
    final_ids: tuple[str, ...]
    top1_score: float
    latency_ms: float


@dataclass
class EvalIndex:
    client: AsyncQdrantClient
    child_store: QdrantStore
    parent_store: QdrantStore
    scope: WorkspaceScope
    children: list[Chunk]
    parents: list[ParentChunk]
    parent_chunks: list[Chunk]
    child_to_parent: dict[str, str]
    parent_to_children: dict[str, list[str]]
    parent_file_id: dict[str, str]
    parent_text: dict[str, str]

    async def close(self) -> None:
        await self.client.close()


def load_cases(path: Path) -> list[Case]:
    import json

    cases: list[Case] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        relevant_ids = tuple(str(item) for item in raw.get("relevant_ids", []))
        relevance = {
            str(chunk_id): int(grade)
            for chunk_id, grade in (raw.get("relevance") or {}).items()
        }
        if not relevance:
            relevance = {chunk_id: 1 for chunk_id in relevant_ids}
        cases.append(
            Case(
                case_id=str(raw["case_id"]),
                question=str(raw["question"]),
                relevant_ids=relevant_ids,
                relevance=relevance,
                file_type=str(raw["file_type"]),
                answerable=bool(raw["answerable"]),
                category=str(raw["category"]),
                source=str(raw.get("source", "")),
                dataset_version=str(raw.get("dataset_version", "")),
            )
        )
    if not cases:
        raise ValueError(f"dataset is empty: {path}")
    return cases


def dataset_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _parent_chunk(parent: ParentChunk) -> Chunk:
    return Chunk(
        chunk_id=parent.parent_id,
        parent_id=None,
        file_id=parent.file_id,
        file_name=parent.file_name,
        file_type=parent.file_type,
        workspace_id=parent.workspace_id,
        version=parent.version,
        status=parent.status,
        page=parent.page,
        start_s=parent.start_s,
        end_s=parent.end_s,
        section_path=parent.section_path,
        content_hash=content_hash(parent.text),
        text=parent.text,
        created_at=parent.created_at,
    )


async def build_index(
    embedder: Embedder,
    sparse: SparseEncoder,
    *,
    corpus: list[SyntheticDocument] | None = None,
) -> EvalIndex:
    corpus = corpus or build_corpus()
    scope = WorkspaceScope(workspace_id=EVAL_WORKSPACE)
    client = AsyncQdrantClient(location=":memory:")
    child_store = QdrantStore(client, collection=CHILD_COLLECTION)
    parent_store = QdrantStore(client, collection=PARENT_COLLECTION)

    chunker = Chunker()
    children: list[Chunk] = []
    parents: list[ParentChunk] = []
    for document in corpus:
        bundle = chunker.build(
            units=to_units(document),
            file_id=document.file_id,
            file_name=document.file_name,
            file_type=document.file_type,
            workspace_id=EVAL_WORKSPACE,
            version=document.version,
            status=document.status,
        )
        children.extend(bundle.children)
        parents.extend(bundle.parents)

    parent_chunks = [_parent_chunk(parent) for parent in parents]

    child_dense = await embedder.embed_documents([chunk.text for chunk in children])
    child_sparse = await sparse.encode_documents([chunk.text for chunk in children])
    await child_store.ensure_collection(len(child_dense[0]))
    await child_store.upsert_chunks(children, child_dense, child_sparse)

    parent_dense = await embedder.embed_documents([chunk.text for chunk in parent_chunks])
    parent_sparse = await sparse.encode_documents([chunk.text for chunk in parent_chunks])
    await parent_store.ensure_collection(len(parent_dense[0]))
    await parent_store.upsert_chunks(parent_chunks, parent_dense, parent_sparse)

    child_to_parent: dict[str, str] = {}
    parent_to_children: dict[str, list[str]] = {}
    for chunk in children:
        if chunk.parent_id is None:
            continue
        child_to_parent[chunk.chunk_id] = chunk.parent_id
        parent_to_children.setdefault(chunk.parent_id, []).append(chunk.chunk_id)

    return EvalIndex(
        client=client,
        child_store=child_store,
        parent_store=parent_store,
        scope=scope,
        children=children,
        parents=parents,
        parent_chunks=parent_chunks,
        child_to_parent=child_to_parent,
        parent_to_children=parent_to_children,
        parent_file_id={parent.parent_id: parent.file_id for parent in parents},
        parent_text={parent.parent_id: parent.text for parent in parents},
    )


def build_backend(
    backend: str,
    settings: Settings | None = None,
) -> tuple[Embedder, SparseEncoder, Reranker | None, str]:
    """Return ``(embedder, sparse, reranker, label)`` for fake or real mode."""

    if backend == "fake":
        return (
            HashingEmbedder(),
            HashingSparse(),
            LexicalReranker(),
            "fake:token-hash-dense + token-hash-sparse + lexical-reranker",
        )
    if backend != "real":
        raise ValueError(f"unknown backend: {backend}")
    settings = settings or Settings()
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is required for --backend real")
    reranker: Reranker | None = (
        CrossEncoderReranker(settings.reranker_model, settings.reranker_timeout_s)
        if settings.enable_reranker
        else None
    )
    return (
        OpenAIEmbedder(settings.embedding_model, settings.openai_api_key),
        FastEmbedBM25(),
        reranker,
        (
            f"real:{settings.embedding_model} + Qdrant/bm25"
            + (f" + {settings.reranker_model}" if reranker else " (no reranker)")
        ),
    )


class RetrievalHarness:
    def __init__(
        self,
        *,
        embedder: Embedder,
        sparse: SparseEncoder,
        index: EvalIndex,
        reranker: Reranker | None = None,
        top_k: int = 5,
        candidate_k: int = 20,
        max_chunks_per_file: int = 4,
        max_context_chars: int = 12_000,
    ) -> None:
        self._embedder = embedder
        self._sparse = sparse
        self._index = index
        self._reranker = reranker
        self.top_k = top_k
        self.candidate_k = candidate_k
        self._max_chunks_per_file = max_chunks_per_file
        self._max_context_chars = max_context_chars
        self._child_hybrid = HybridRetriever(
            embedder=embedder,
            sparse_encoder=sparse,
            store=index.child_store,
            rewriter=None,
            rrf_k=60,
            prefetch_k=max(candidate_k, top_k),
        )
        self._parent_hybrid = HybridRetriever(
            embedder=embedder,
            sparse_encoder=sparse,
            store=index.parent_store,
            rewriter=None,
            rrf_k=60,
            prefetch_k=max(candidate_k, top_k),
        )

    @property
    def index(self) -> EvalIndex:
        return self._index

    def relevance_for(self, case: Case, level: str) -> dict[str, int]:
        if level == "child":
            return dict(case.relevance)
        parent_relevance: dict[str, int] = {}
        for chunk_id, grade in case.relevance.items():
            parent_id = self._index.child_to_parent.get(chunk_id)
            if parent_id is None:
                continue
            parent_relevance[parent_id] = max(
                parent_relevance.get(parent_id, 0), grade
            )
        return parent_relevance

    async def run_case(self, case: Case) -> dict[str, VariantRun]:
        runs: dict[str, VariantRun] = {}
        for variant in VARIANT_ORDER:
            runs[variant] = await self.run_variant(case, variant)
        return runs

    async def run_variant(self, case: Case, variant: str) -> VariantRun:
        started = time.perf_counter()
        level = VARIANT_LEVEL[variant]

        if variant == "dense":
            dense = await self._embedder.embed_query(case.question)
            hits = await self._index.child_store.dense_search(
                self._index.scope, dense_query=dense, limit=self.candidate_k
            )
            candidates = self._wrap(hits)
            final_ids = self._select_child(candidates)
            top1 = candidates[0].score if candidates else 0.0
        elif variant == "sparse":
            sparse = await self._sparse.encode_query(case.question)
            hits = await self._index.child_store.sparse_search(
                self._index.scope, sparse_query=sparse, limit=self.candidate_k
            )
            candidates = self._wrap(hits)
            final_ids = self._select_child(candidates)
            top1 = candidates[0].score if candidates else 0.0
        elif variant == "hybrid":
            outcome = await self._child_hybrid.retrieve(
                case.question, self._index.scope, top_k=self.candidate_k
            )
            candidates = outcome.candidates
            final_ids = self._select_child(candidates)
            top1 = candidates[0].score if candidates else 0.0
        elif variant == "hybrid_rerank":
            outcome = await self._child_hybrid.retrieve(
                case.question, self._index.scope, top_k=self.candidate_k
            )
            candidates = outcome.candidates
            if self._reranker is not None and candidates:
                candidates = await self._reranker.rerank(
                    case.question, candidates, top_k=self.candidate_k
                )
            final_ids = self._select_child(candidates)
            top1 = candidates[0].score if candidates else 0.0
        elif variant == "parent_child_on":
            outcome = await self._child_hybrid.retrieve(
                case.question, self._index.scope, top_k=self.candidate_k
            )
            parent_ids: list[str] = []
            seen: set[str] = set()
            for item in outcome.candidates:
                parent_id = self._index.child_to_parent.get(item.chunk.chunk_id)
                if parent_id is not None and parent_id not in seen:
                    seen.add(parent_id)
                    parent_ids.append(parent_id)
            candidates = outcome.candidates
            final_ids = self._select_parents(parent_ids)
            top1 = candidates[0].score if candidates else 0.0
        elif variant == "parent_child_off":
            outcome = await self._parent_hybrid.retrieve(
                case.question, self._index.scope, top_k=self.candidate_k
            )
            candidates = outcome.candidates
            parent_ids = [item.chunk.chunk_id for item in candidates]
            final_ids = self._select_parents(parent_ids)
            top1 = candidates[0].score if candidates else 0.0
        else:
            raise ValueError(f"unknown variant: {variant}")

        latency_ms = (time.perf_counter() - started) * 1000.0
        return VariantRun(
            case_id=case.case_id,
            variant=variant,
            level=level,
            candidate_ids=tuple(self._candidate_ids(variant, candidates)),
            final_ids=tuple(final_ids),
            top1_score=float(top1),
            latency_ms=latency_ms,
        )

    @staticmethod
    def _wrap(hits) -> list[RetrievedChunk]:  # type: ignore[no-untyped-def]
        return [
            RetrievedChunk(
                chunk=chunk,
                score=score,
                first_stage_score=score,
                source="hybrid",
            )
            for chunk, score in hits
        ]

    def _candidate_ids(self, variant: str, candidates) -> list[str]:  # type: ignore[no-untyped-def]
        if variant in {"parent_child_on"}:
            parent_ids: list[str] = []
            seen: set[str] = set()
            for item in candidates:
                parent_id = self._index.child_to_parent.get(item.chunk.chunk_id)
                if parent_id is not None and parent_id not in seen:
                    seen.add(parent_id)
                    parent_ids.append(parent_id)
            return parent_ids
        return [item.chunk.chunk_id for item in candidates]

    def _select_child(self, candidates: list[RetrievedChunk]) -> list[str]:
        selected = select_evidence(
            candidates,
            max_context_chars=self._max_context_chars,
            top_k=self.top_k,
            max_chunks_per_file=self._max_chunks_per_file,
        )
        return [item.chunk.chunk_id for item in selected]

    def _select_parents(self, parent_ids: list[str]) -> list[str]:
        selected: list[str] = []
        per_file: dict[str, int] = {}
        for parent_id in parent_ids:
            if parent_id in selected:
                continue
            file_id = self._index.parent_file_id.get(parent_id, parent_id)
            if per_file.get(file_id, 0) >= self._max_chunks_per_file:
                continue
            per_file[file_id] = per_file.get(file_id, 0) + 1
            selected.append(parent_id)
            if len(selected) >= self.top_k:
                break
        return selected

"""Application composition root. All interfaces are replaceable for tests."""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.core.llm import LangChainStructuredLLM, StructuredLLM
from app.core.session_auth import OpaqueTokenAuthenticator
from app.db.repository import SQLiteRepository
from app.generation.answer import AnswerGenerator
from app.generation.claim_check import ClaimChecker, LLMClaimChecker
from app.ingestion.chunking import Chunker
from app.ingestion.parsers import default_parser_registry
from app.ingestion.parsers.base import ParserRegistry
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.redaction import Redactor, create_redactor
from app.retrieval.embeddings import (
    Embedder,
    OpenAIEmbedder,
    UnavailableEmbedder,
)
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.parent_store import SQLiteParentStore
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.sparse import FastEmbedBM25, SparseEncoder
from app.retrieval.store import QdrantStore, create_store
from app.storage.files import LocalFileStorage
from app.tasks.runner import TaskRunner
from app.triage.classifier import CheapLocalClassifier, FallbackClassifier, LLMTriageClassifier


def _build_vision_describer(model: str, api_key: str) -> Callable[[Path], str]:
    def describe(path: Path) -> str:
        from langchain_core.messages import HumanMessage
        from langchain_openai import ChatOpenAI

        data = base64.b64encode(path.read_bytes()).decode("ascii")
        suffix = path.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if suffix in {"jpg", "jpeg"} else f"image/{suffix}"
        llm = ChatOpenAI(model=model, api_key=api_key, timeout=30)
        msg = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Describe readable text and key visual content in this image "
                        "for document search. Be factual and concise."
                    ),
                },
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
            ]
        )
        response = llm.invoke([msg])
        content = response.content
        return content if isinstance(content, str) else str(content)

    return describe


@dataclass
class Overrides:
    """Opt-in dependency replacement for tests and offline evaluation."""

    embedder: Embedder | None = None
    sparse_encoder: SparseEncoder | None = None
    reranker: Reranker | None = None
    llm: StructuredLLM | None = None
    claim_checker: ClaimChecker | None = None
    redactor: Redactor | None = None
    parsers: ParserRegistry | None = None
    qdrant_client: AsyncQdrantClient | None = None


class Container:
    def __init__(self, settings: Settings, overrides: Overrides | None = None) -> None:
        self.settings = settings
        overrides = overrides or Overrides()

        self.repository = SQLiteRepository(settings.db_path)
        self.authenticator = OpaqueTokenAuthenticator(self.repository)
        self.parents = SQLiteParentStore(settings.db_path)
        self.storage = LocalFileStorage(settings.data_dir / "files")
        self.store: QdrantStore = create_store(settings, overrides.qdrant_client)

        if overrides.embedder is not None:
            self.embedder: Embedder = overrides.embedder
        elif settings.openai_api_key:
            self.embedder = OpenAIEmbedder(settings.embedding_model, settings.openai_api_key)
        else:
            self.embedder = UnavailableEmbedder()

        self.sparse: SparseEncoder = overrides.sparse_encoder or FastEmbedBM25()
        if overrides.reranker is not None:
            self.reranker: Reranker | None = overrides.reranker
        elif settings.enable_reranker:
            self.reranker = CrossEncoderReranker(
                settings.reranker_model, settings.reranker_timeout_s
            )
        else:
            self.reranker = None

        if overrides.llm is not None:
            self.llm: StructuredLLM | None = overrides.llm
        elif settings.openai_api_key:
            self.llm = LangChainStructuredLLM(
                settings.llm_model, settings.openai_api_key
            )
        else:
            self.llm = None

        if overrides.claim_checker is not None:
            self.claim_checker: ClaimChecker | None = overrides.claim_checker
        elif self.llm is not None:
            self.claim_checker = LLMClaimChecker(self.llm)
        else:
            self.claim_checker = None

        self.redactor: Redactor = overrides.redactor or create_redactor(
            settings.redaction_provider
        )
        vision_describer = None
        if settings.enable_vision_fallback and settings.openai_api_key:
            vision_describer = _build_vision_describer(
                settings.vision_model or settings.llm_model,
                settings.openai_api_key,
            )
        self.parsers: ParserRegistry = overrides.parsers or default_parser_registry(
            max_video_seconds=settings.max_video_seconds,
            video_frame_interval_s=settings.video_frame_interval_s,
            video_frame_mode=settings.video_frame_mode,
            video_scene_threshold=settings.video_scene_threshold,
            vision_describer=vision_describer,
            vision_fallback_enabled=settings.enable_vision_fallback,
            ocr_low_confidence=settings.ocr_low_confidence,
        )
        self.chunker = Chunker()
        self.runner = TaskRunner(
            inline=settings.tasks_inline, concurrency=settings.worker_concurrency
        )

        self.pipeline = IngestionPipeline(
            settings=settings,
            repository=self.repository,
            storage=self.storage,
            parsers=self.parsers,
            redactor=self.redactor,
            chunker=self.chunker,
            embedder=self.embedder,
            sparse_encoder=self.sparse,
            store=self.store,
            parents=self.parents,
        )
        self.rewriter = QueryRewriter(self.llm, enabled=settings.enable_query_rewrite)
        self.retriever = HybridRetriever(
            embedder=self.embedder,
            sparse_encoder=self.sparse,
            store=self.store,
            rewriter=self.rewriter,
            rrf_k=settings.rrf_k,
            prefetch_k=settings.prefetch_k,
            enable_multi_query=settings.enable_multi_query or settings.enable_query_rewrite,
            enable_coverage_check=settings.enable_coverage_check,
        )
        self.answerer = AnswerGenerator(
            llm=self.llm,
            claim_checker=self.claim_checker,
            settings=settings,
        )
        if settings.triage_mode == "llm":
            primary = LLMTriageClassifier(self.llm, enabled=settings.enable_triage)
        else:
            primary = CheapLocalClassifier(enabled=settings.enable_triage)
        self.classifier = FallbackClassifier(primary)

    async def initialize(self) -> None:
        self.settings.ensure_directories()
        await self.repository.initialize()
        await self.parents.ensure_schema()
        await self.runner.start()

    async def shutdown(self) -> None:
        await self.runner.shutdown()
        await self.store.close()

    def health_flags(self) -> dict[str, Any]:
        embedder_status = (
            "configured"
            if not isinstance(self.embedder, UnavailableEmbedder)
            else "not_configured"
        )
        return {
            "llm": "configured" if self.llm is not None else "not_configured",
            "embedder": embedder_status,
        }

"""Shared test harness. Everything is local and deterministic."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.container import Overrides
from app.core.schemas import FileType
from app.ingestion.parsers.base import ParserRegistry
from app.ingestion.redaction import RegexRedactor
from app.main import create_app
from tests.fakes import (
    FakeClaimChecker,
    FakeEmbedder,
    FakeLLM,
    FakeParser,
    FakeReranker,
    FakeSparseEncoder,
    default_units,
)


@dataclass
class Harness:
    app: object
    client: httpx.AsyncClient
    settings: Settings
    llm: FakeLLM
    claim_checker: FakeClaimChecker
    reranker: FakeReranker

    @property
    def container(self):  # type: ignore[no-untyped-def]
        return self.app.state.container


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "test.sqlite3",
        qdrant_path=None,
        openai_api_key=None,
        tasks_inline=True,
        enable_reranker=True,
        enable_claim_check=True,
        enable_triage=False,
        enable_query_rewrite=False,
        redaction_provider="regex",
        min_evidence_score=0.15,
        top_k=5,
        prefetch_k=10,
    )


@asynccontextmanager
async def running_app(
    tmp_path: Path,
    *,
    units=None,  # type: ignore[no-untyped-def]
    llm: FakeLLM | None = None,
    claim_checker: FakeClaimChecker | None = None,
    reranker: FakeReranker | None = None,
    embedder=None,  # type: ignore[no-untyped-def]
) -> AsyncIterator[Harness]:
    settings = make_settings(tmp_path)
    settings.ensure_directories()
    fake_llm = llm or FakeLLM()
    fake_claim = claim_checker or FakeClaimChecker()
    fake_reranker = reranker or FakeReranker()
    registry = ParserRegistry(
        [FakeParser(FileType.PDF, default_units() if units is None else units)]
    )
    qdrant = AsyncQdrantClient(location=":memory:")
    overrides = Overrides(
        embedder=embedder or FakeEmbedder(),
        sparse_encoder=FakeSparseEncoder(),
        reranker=fake_reranker,
        llm=fake_llm,
        claim_checker=fake_claim,
        redactor=RegexRedactor(),
        parsers=registry,
        qdrant_client=qdrant,
    )
    app = create_app(settings, overrides)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield Harness(
                app=app,
                client=client,
                settings=settings,
                llm=fake_llm,
                claim_checker=fake_claim,
                reranker=fake_reranker,
            )


async def create_session(client: httpx.AsyncClient) -> tuple[str, str]:
    response = await client.post("/sessions")
    assert response.status_code == 200, response.text
    body = response.json()
    return body["session_token"], body["workspace_id"]


def pdf_bytes(text: str = "Synthetic warranty handbook") -> bytes:
    return b"%PDF-1.4\n" + text.encode("utf-8") + b"\n%%EOF\n"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"

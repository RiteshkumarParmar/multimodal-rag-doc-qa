"""Deterministic fakes. Tests never call OpenAI, OCR, ASR or the real reranker."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from qdrant_client import models as qm

from app.core.schemas import (
    Claim,
    ClaimCheckResult,
    FileType,
    RetrievedChunk,
    SupportAnswer,
)
from app.ingestion.parsers.base import ParsedUnit
from app.ingestion.redaction import RegexRedactor
from app.triage.classifier import IntentDecision

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class FakeEmbedder:
    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokens(text):
            index = int(hashlib.sha256(token.encode()).hexdigest(), 16) % self.dimension
            vector[index] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeSparseEncoder:
    def _sparse(self, text: str) -> qm.SparseVector:
        counts: dict[int, float] = {}
        for token in tokens(text):
            index = int(hashlib.sha256(token.encode()).hexdigest(), 16) % 100_003
            counts[index] = counts.get(index, 0.0) + 1.0
        indices = sorted(counts)
        return qm.SparseVector(
            indices=indices, values=[counts[index] for index in indices]
        )

    async def encode_documents(self, texts: list[str]) -> list[qm.SparseVector]:
        return [self._sparse(text) for text in texts]

    async def encode_query(self, text: str) -> qm.SparseVector:
        return self._sparse(text)


class FakeReranker:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    async def rerank(
        self, query: str, documents: list[RetrievedChunk], *, top_k: int
    ) -> list[RetrievedChunk]:
        self.calls += 1
        if self.fail:
            raise TimeoutError("reranker timed out")
        query_tokens = set(tokens(query))
        scored: list[tuple[RetrievedChunk, float]] = []
        for document in documents:
            overlap = len(query_tokens & set(tokens(document.chunk.text)))
            score = 0.5 + overlap / max(1, len(query_tokens))
            scored.append((document, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            document.model_copy(
                update={
                    "score": score,
                    "first_stage_score": document.score,
                    "source": "reranked",
                }
            )
            for document, score in scored[:top_k]
        ]


class FakeLLM:
    def __init__(
        self,
        *,
        citations: list[str] | None = None,
        answer: str = "The fictional warranty period is two years.",
        insufficient: bool = False,
        fail: bool = False,
    ) -> None:
        self.citations = citations
        self.answer = answer
        self.insufficient = insufficient
        self.fail = fail
        self.calls = 0

    async def invoke(self, schema, *, system: str, user: str):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.fail:
            raise RuntimeError("model unavailable")
        if schema is SupportAnswer:
            evidence_ids = re.findall(r'<evidence id="([^"]+)"', user)
            citations = self.citations
            if citations is None:
                citations = evidence_ids[:1]
            claims = (
                [Claim(text=self.answer, source_chunk_ids=citations)]
                if self.answer.strip()
                else []
            )
            return SupportAnswer(
                answer=self.answer,
                claims=claims,
                outcome="abstained" if self.insufficient else "answered",
            )
        if schema.__name__ == "ClaimAssessment":
            return schema(supported=True, unsupported_claims=[])
        if schema is IntentDecision:
            return IntentDecision(intent="lookup")
        if schema.__name__ == "QueryVariants":
            return schema(variants=[])
        raise AssertionError(f"unexpected schema {schema}")


class FakeClaimChecker:
    def __init__(self, *, supported: bool = True, fail: bool = False) -> None:
        self.supported = supported
        self.fail = fail
        self.calls = 0

    async def check(self, *, question: str, answer: str, evidence: list[RetrievedChunk]):
        self.calls += 1
        if self.fail:
            raise RuntimeError("claim checker unavailable")
        return ClaimCheckResult(
            supported=self.supported,
            unsupported_claims=[] if self.supported else ["unsupported statement"],
        )


class FakeParser:
    def __init__(self, file_type: FileType, units: list[ParsedUnit]) -> None:
        self.file_type = file_type
        self.units = units
        self.calls = 0

    def parse(self, path: Path, *, file_name: str) -> list[ParsedUnit]:
        self.calls += 1
        assert path.exists()
        return list(self.units)


class IdentityRedactor:
    def redact(self, text: str) -> str:
        return text


def default_units() -> list[ParsedUnit]:
    return [
        ParsedUnit(
            text=(
                "Fictional Acme Corporation warranty policy. The warranty period is two years "
                "from the purchase date. Claims go to synthetic-support@example.test."
            ),
            page=3,
            section_path=["Warranty"],
        )
    ]


__all__ = [
    "FakeClaimChecker",
    "FakeEmbedder",
    "FakeLLM",
    "FakeParser",
    "FakeReranker",
    "FakeSparseEncoder",
    "IdentityRedactor",
    "RegexRedactor",
    "default_units",
    "tokens",
]

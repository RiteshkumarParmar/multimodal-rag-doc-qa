"""Offline deterministic embedding backends used only for harness checks."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from qdrant_client import models as qm

from app.core.schemas import Claim, ClaimCheckResult, RetrievedChunk, SupportAnswer

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbedder:
    """Token-hash bag of words. Not a semantic model; harness checks only."""

    def __init__(self, dimension: int = 128) -> None:
        self._dimension = dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for token in _tokens(text):
            index = int(hashlib.sha256(token.encode()).hexdigest(), 16) % self._dimension
            vector[index] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector


class HashingSparse:
    async def encode_documents(self, texts: list[str]) -> list[qm.SparseVector]:
        return [self._vector(text) for text in texts]

    async def encode_query(self, text: str) -> qm.SparseVector:
        return self._vector(text)

    def _vector(self, text: str) -> qm.SparseVector:
        counts: dict[int, float] = {}
        for token in _tokens(text):
            index = int(hashlib.sha256(token.encode()).hexdigest(), 16) % 100_003
            counts[index] = counts.get(index, 0.0) + 1.0
        indices = sorted(counts)
        return qm.SparseVector(
            indices=indices, values=[counts[index] for index in indices]
        )


class LexicalReranker:
    """Deterministic BM25-style reranker for offline evaluation.

    This is a real lexical algorithm, but it is not a semantic cross-encoder. It
    exists so the evaluation harness can compare "hybrid" with and without a
    reranking stage without downloading model weights or calling an API.
    """

    def __init__(self, *, k1: float = 1.2, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b

    async def rerank(
        self,
        query: str,
        documents: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not documents:
            return []
        query_terms = list(dict.fromkeys(_tokens(query)))
        document_tokens = [_tokens(document.chunk.text) for document in documents]
        if not query_terms:
            return documents[:top_k]

        count = len(documents)
        document_frequency: Counter[str] = Counter()
        for tokens in document_tokens:
            document_frequency.update(set(tokens))
        average_length = sum(len(tokens) for tokens in document_tokens) / max(1, count)

        scored: list[tuple[RetrievedChunk, float]] = []
        for document, tokens in zip(documents, document_tokens, strict=True):
            frequencies = Counter(tokens)
            length = max(1, len(tokens))
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                df = document_frequency[term]
                idf = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + self._k1 * (
                    1.0 - self._b + self._b * length / average_length
                )
                score += idf * (frequency * (self._k1 + 1.0)) / denominator
            normalised_query = " ".join(_tokens(query))
            normalised_text = " ".join(tokens)
            if normalised_query and normalised_query in normalised_text:
                score += 2.0
            scored.append((document, score))

        scored.sort(key=lambda item: (-item[1], item[0].chunk.chunk_id))
        return [
            document.model_copy(
                update={
                    "score": float(score),
                    "first_stage_score": document.first_stage_score
                    if document.first_stage_score is not None
                    else document.score,
                    "source": "reranked",
                }
            )
            for document, score in scored[:top_k]
        ]


class FakeAnswerLLM:
    """Deterministic extractive LLM for offline answer-eval plumbing.

    It is intentionally simple: it extracts a short answer from the top evidence
    blocks and cites them. It is labelled ``fake-extractive`` in reports and must
    not be presented as a real model quality result.
    """

    name = "fake-extractive"

    async def invoke(self, schema, *, system: str, user: str):  # type: ignore[no-untyped-def]
        if schema is SupportAnswer:
            evidence_ids = re.findall(r'<evidence id="([^"]+)"', user)
            if not evidence_ids:
                return SupportAnswer(
                    answer="not enough information", claims=[], outcome="abstained"
                )

            question_match = re.search(r"<question>(.*?)</question>", user, flags=re.DOTALL)
            question = question_match.group(1) if question_match else ""
            q_tokens = {t for t in _tokens(question) if len(t) > 2}
            stop = {
                "what", "how", "does", "the", "and", "for", "with", "can", "you",
                "are", "was", "were", "when", "which", "that", "this", "from",
                "have", "has", "had", "not", "but", "any", "all", "its", "our",
            }
            q_tokens -= stop

            # Pick the first two evidence blocks; keep the answer short and grounded.
            selected = evidence_ids[:2]
            snippets: list[str] = []
            evidence_tokens: set[str] = set()
            for chunk_id in selected:
                match = re.search(
                    rf'<evidence id="{re.escape(chunk_id)}"[^>]*>\n(.*?)\n</evidence>',
                    user,
                    flags=re.DOTALL,
                )
                if not match:
                    continue
                text = " ".join(match.group(1).split())
                evidence_tokens.update(_tokens(text))
                snippets.append(text[:220].rstrip())

            overlap = q_tokens & evidence_tokens
            if q_tokens and len(overlap) < 1:
                return SupportAnswer(
                    answer="not enough information",
                    claims=[],
                    outcome="abstained",
                )

            answer = " ".join(snippets).strip()
            if not answer:
                return SupportAnswer(
                    answer="not enough information", claims=[], outcome="abstained"
                )
            return SupportAnswer(
                answer=answer,
                claims=[Claim(text=answer, source_chunk_ids=selected)],
                outcome="answered",
            )

        # Claim checker schema (ClaimAssessment) is handled by FakeClaimChecker below.
        if schema.__name__ == "ClaimAssessment":
            return schema(supported=True, unsupported_claims=[])
        if schema.__name__ == "IntentDecision":
            return schema(intent="lookup")
        if schema.__name__ == "QueryVariants":
            return schema(variants=[])
        raise AssertionError(f"unexpected schema {schema}")


class FakeClaimChecker:
    """Deterministic claim checker for offline eval plumbing."""

    async def check(self, *, question: str, answer: str, evidence: list[RetrievedChunk]):
        return ClaimCheckResult(supported=True, unsupported_claims=[], checked=True)

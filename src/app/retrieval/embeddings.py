"""Dense embedding interface plus the OpenAI implementation."""

from __future__ import annotations

import asyncio
from typing import Protocol

from app.core.errors import RetrievalError


class Embedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    """Wraps LangChain OpenAIEmbeddings; the vector dimension is read from responses."""
    def __init__(self, model: str, api_key: str) -> None:
        self._model = model
        self._api_key = api_key
        self._dimension: int | None = None

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def _client(self):  # type: ignore[no-untyped-def]
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=self._model, api_key=self._api_key)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = await self._client().aembed_documents(texts)
        except Exception as exc:
            raise RetrievalError("embedding request failed") from exc
        if not vectors or not vectors[0]:
            raise RetrievalError("embedding response was empty")
        self._check_dimension(len(vectors[0]))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        try:
            vector = await self._client().aembed_query(text)
        except Exception as exc:
            raise RetrievalError("query embedding failed") from exc
        if not vector:
            raise RetrievalError("query embedding was empty")
        self._check_dimension(len(vector))
        return vector

    def _check_dimension(self, dimension: int) -> None:
        if self._dimension is None:
            self._dimension = dimension
        elif self._dimension != dimension:
            raise RetrievalError("embedding dimension changed between calls")


async def embed_in_batches(
    embedder: Embedder,
    texts: list[str],
    *,
    batch_size: int = 64,
) -> list[list[float]]:
    """Bounded batches, executed independently and gathered."""

    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    results = await asyncio.gather(*(embedder.embed_documents(batch) for batch in batches))
    return [vector for batch in results for vector in batch]


class UnavailableEmbedder:
    """Fails explicitly when no embedding credentials are configured."""

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RetrievalError("embedding provider is not configured")

    async def embed_query(self, text: str) -> list[float]:
        raise RetrievalError("embedding provider is not configured")

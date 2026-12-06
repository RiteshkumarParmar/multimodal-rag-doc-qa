"""Sparse (BM25) encoding interface. FastEmbed runs off the event loop."""

from __future__ import annotations

import asyncio
from typing import Protocol

from qdrant_client import models as qm

from app.core.errors import RetrievalError


class SparseEncoder(Protocol):
    async def encode_documents(self, texts: list[str]) -> list[qm.SparseVector]: ...

    async def encode_query(self, text: str) -> qm.SparseVector: ...


class FastEmbedBM25:
    """Local BM25 sparse vectors via FastEmbed's Qdrant/bm25 model."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self._model_name = model_name
        self._model = None

    def _get_model(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self._model_name)
        return self._model

    def _encode_sync(self, texts: list[str]) -> list[qm.SparseVector]:
        model = self._get_model()
        return [
            qm.SparseVector(indices=list(item.indices), values=list(item.values))
            for item in model.embed(texts)
        ]

    async def encode_documents(self, texts: list[str]) -> list[qm.SparseVector]:
        if not texts:
            return []
        try:
            return await asyncio.to_thread(self._encode_sync, texts)
        except Exception as exc:
            raise RetrievalError("sparse encoding failed") from exc

    async def encode_query(self, text: str) -> qm.SparseVector:
        vectors = await self.encode_documents([text])
        if not vectors:
            raise RetrievalError("sparse query encoding returned nothing")
        return vectors[0]

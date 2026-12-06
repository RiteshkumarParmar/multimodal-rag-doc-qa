"""Qdrant storage: named dense+sparse vectors, hybrid RRF search, scoped payloads."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from app.config import Settings
from app.core.errors import RetrievalError, ScopeError
from app.core.schemas import Chunk, DocumentStatus, WorkspaceScope, chunk_payload
from app.retrieval.filters import build_scope_filter, require_filter

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
POINT_NAMESPACE = uuid.UUID("b8f2a0d4-7f5a-4cbb-a432-9a9f0f4b1f11")


def point_id_for_chunk(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"docqa:{chunk_id}"))


class QdrantStore:
    def __init__(
        self,
        client: AsyncQdrantClient,
        *,
        collection: str,
        rrf_k: int = 60,
    ) -> None:
        self._client = client
        self._collection = collection
        self._rrf_k = rrf_k
        self._dimension: int | None = None

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    @property
    def collection(self) -> str:
        return self._collection

    async def close(self) -> None:
        await self._client.close()

    async def ensure_collection(self, dimension: int) -> None:
        if dimension <= 0:
            raise RetrievalError("dense dimension must be positive")
        if await self._client.collection_exists(self._collection):
            info = await self._client.get_collection(self._collection)
            vectors = info.config.params.vectors
            size = None
            if isinstance(vectors, dict) and DENSE_VECTOR in vectors:
                size = vectors[DENSE_VECTOR].size
            if size != dimension:
                raise RetrievalError(
                    f"collection dense dimension {size} does not match embedder {dimension}"
                )
            self._dimension = dimension
            return

        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE_VECTOR: qm.VectorParams(size=dimension, distance=qm.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE_VECTOR: qm.SparseVectorParams()},
        )
        for field, schema in (
            ("workspace_id", qm.PayloadSchemaType.KEYWORD),
            ("status", qm.PayloadSchemaType.KEYWORD),
            ("file_id", qm.PayloadSchemaType.KEYWORD),
            ("file_type", qm.PayloadSchemaType.KEYWORD),
            ("version", qm.PayloadSchemaType.INTEGER),
        ):
            await self._client.create_payload_index(
                collection_name=self._collection,
                field_name=field,
                field_schema=schema,
            )
        self._dimension = dimension
        logger.info("qdrant collection created")

    async def upsert_chunks(
        self,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[qm.SparseVector],
    ) -> None:
        if not chunks:
            return
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise RetrievalError("chunk/vector count mismatch")
        if self._dimension is None:
            await self.ensure_collection(len(dense_vectors[0]))
        points = [
            qm.PointStruct(
                id=point_id_for_chunk(chunk.chunk_id),
                vector={
                    DENSE_VECTOR: dense,
                    SPARSE_VECTOR: sparse,
                },
                payload=chunk_payload(chunk),
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]
        await self._client.upsert(
            collection_name=self._collection,
            points=points,
            wait=True,
        )

    async def delete_file_version(
        self,
        scope: WorkspaceScope,
        file_id: str,
        version: int,
    ) -> None:
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="workspace_id", match=qm.MatchValue(value=scope.workspace_id)
                ),
                qm.FieldCondition(key="file_id", match=qm.MatchValue(value=file_id)),
                qm.FieldCondition(key="version", match=qm.MatchValue(value=version)),
            ]
        )
        await self._client.delete(
            collection_name=self._collection,
            points_selector=qm.FilterSelector(filter=flt),
            wait=True,
        )

    async def supersede_older_versions(
        self,
        scope: WorkspaceScope,
        file_id: str,
        new_version: int,
    ) -> None:
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="workspace_id", match=qm.MatchValue(value=scope.workspace_id)
                ),
                qm.FieldCondition(key="file_id", match=qm.MatchValue(value=file_id)),
                qm.FieldCondition(
                    key="version", range=qm.Range(lt=new_version)
                ),
            ]
        )
        await self._client.set_payload(
            collection_name=self._collection,
            payload={"status": DocumentStatus.SUPERSEDED.value},
            points=qm.FilterSelector(filter=flt),
            wait=True,
        )

    async def set_file_version_status(
        self,
        scope: WorkspaceScope,
        file_id: str,
        version: int,
        status: DocumentStatus,
    ) -> None:
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="workspace_id", match=qm.MatchValue(value=scope.workspace_id)
                ),
                qm.FieldCondition(key="file_id", match=qm.MatchValue(value=file_id)),
                qm.FieldCondition(key="version", match=qm.MatchValue(value=version)),
            ]
        )
        await self._client.set_payload(
            collection_name=self._collection,
            payload={"status": status.value},
            points=qm.FilterSelector(filter=flt),
            wait=True,
        )

    async def delete_file(self, scope: WorkspaceScope, file_id: str) -> None:
        if not await self._client.collection_exists(self._collection):
            return
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="workspace_id", match=qm.MatchValue(value=scope.workspace_id)
                ),
                qm.FieldCondition(key="file_id", match=qm.MatchValue(value=file_id)),
            ]
        )
        await self._client.delete(
            collection_name=self._collection,
            points_selector=qm.FilterSelector(filter=flt),
            wait=True,
        )

    def _fusion_query(self) -> Any:
        rrf_query = getattr(qm, "RrfQuery", None)
        rrf = getattr(qm, "Rrf", None)
        if rrf_query is not None and rrf is not None:
            return rrf_query(rrf=rrf(k=self._rrf_k))
        return qm.FusionQuery(fusion=qm.Fusion.RRF)

    @staticmethod
    def _hits_from_response(
        scope: WorkspaceScope,
        response: Any,
    ) -> list[tuple[Chunk, float]]:
        hits: list[tuple[Chunk, float]] = []
        for point in response.points:
            if not point.payload:
                continue
            chunk = Chunk.model_validate(point.payload)
            if chunk.workspace_id != scope.workspace_id:
                # Defense in depth: a server-side filter should already prevent this.
                raise RetrievalError("retrieved chunk escaped workspace scope")
            hits.append((chunk, float(point.score)))
        return hits

    async def _single_vector_search(
        self,
        scope: WorkspaceScope,
        *,
        using: str,
        query: Any,
        limit: int,
        file_ids: list[str] | None,
    ) -> list[tuple[Chunk, float]]:
        if limit <= 0 or not await self._client.collection_exists(self._collection):
            return []
        flt = require_filter(build_scope_filter(scope, file_ids=file_ids))
        try:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=query,
                using=using,
                query_filter=flt,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except ScopeError:
            raise
        except Exception as exc:
            logger.warning(
                "single-vector query failed",
                extra={"using": using, "error_type": type(exc).__name__},
            )
            raise RetrievalError(f"{using} retrieval failed") from exc
        return self._hits_from_response(scope, response)

    async def dense_search(
        self,
        scope: WorkspaceScope,
        *,
        dense_query: list[float],
        limit: int,
        file_ids: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        return await self._single_vector_search(
            scope,
            using=DENSE_VECTOR,
            query=dense_query,
            limit=limit,
            file_ids=file_ids,
        )

    async def sparse_search(
        self,
        scope: WorkspaceScope,
        *,
        sparse_query: qm.SparseVector,
        limit: int,
        file_ids: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        return await self._single_vector_search(
            scope,
            using=SPARSE_VECTOR,
            query=sparse_query,
            limit=limit,
            file_ids=file_ids,
        )

    async def hybrid_search(
        self,
        scope: WorkspaceScope,
        *,
        dense_query: list[float],
        sparse_query: qm.SparseVector,
        limit: int,
        prefetch_limit: int,
        file_ids: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not await self._client.collection_exists(self._collection):
            return []
        flt = require_filter(build_scope_filter(scope, file_ids=file_ids))
        try:
            response = await self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    qm.Prefetch(
                        query=dense_query,
                        using=DENSE_VECTOR,
                        limit=prefetch_limit,
                        filter=flt,
                    ),
                    qm.Prefetch(
                        query=sparse_query,
                        using=SPARSE_VECTOR,
                        limit=prefetch_limit,
                        filter=flt,
                    ),
                ],
                query=self._fusion_query(),
                query_filter=flt,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except ScopeError:
            raise
        except Exception as exc:
            logger.warning("hybrid query failed", extra={"error_type": type(exc).__name__})
            raise RetrievalError("hybrid retrieval failed") from exc

        return self._hits_from_response(scope, response)

    async def count_published(self, scope: WorkspaceScope) -> int:
        if not await self._client.collection_exists(self._collection):
            return 0
        flt = require_filter(build_scope_filter(scope))
        result = await self._client.count(
            collection_name=self._collection,
            count_filter=flt,
            exact=True,
        )
        return int(result.count)


def create_store(settings: Settings, client: AsyncQdrantClient | None = None) -> QdrantStore:
    if client is None:
        if settings.qdrant_path is not None:
            path = str(settings.qdrant_path)
            if path == ":memory:":
                client = AsyncQdrantClient(location=":memory:")
            else:
                client = AsyncQdrantClient(path=path)
        else:
            client = AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=30,
            )
    return QdrantStore(client, collection=settings.qdrant_collection, rrf_k=settings.rrf_k)

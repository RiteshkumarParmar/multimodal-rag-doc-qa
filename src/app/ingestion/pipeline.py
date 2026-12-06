"""Idempotent, versioned ingestion pipeline. One failure never publishes partial chunks."""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from pathlib import Path

from app.config import Settings
from app.core.errors import AppError, IngestionError, ScopeError
from app.core.schemas import (
    DocumentStatus,
    FileRecord,
    FileStatus,
    WorkspaceScope,
)
from app.core.scope import require_workspace
from app.db.repository import Repository
from app.ingestion.chunking import Chunker
from app.ingestion.parsers.base import ParserRegistry
from app.ingestion.redaction import Redactor
from app.retrieval.embeddings import Embedder, embed_in_batches
from app.retrieval.parent_store import ParentStore
from app.retrieval.sparse import SparseEncoder
from app.retrieval.store import QdrantStore
from app.storage.files import FileStorage

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        repository: Repository,
        storage: FileStorage,
        parsers: ParserRegistry,
        redactor: Redactor,
        chunker: Chunker,
        embedder: Embedder,
        sparse_encoder: SparseEncoder,
        store: QdrantStore,
        parents: ParentStore,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._storage = storage
        self._parsers = parsers
        self._redactor = redactor
        self._chunker = chunker
        self._embedder = embedder
        self._sparse = sparse_encoder
        self._store = store
        self._parents = parents

    async def ingest(self, file_id: str) -> FileStatus:
        record = await self._get_record(file_id)
        scope = require_workspace(record.workspace_id)

        if record.status is FileStatus.READY:
            return FileStatus.READY
        await self._repository.update_file_status(scope, file_id, FileStatus.PROCESSING)
        temp_dir = Path(tempfile.mkdtemp(prefix="docqa-parse-", dir=self._settings.data_dir))
        try:
            await self._ingest_record(record, scope, temp_dir)
        except ScopeError:
            raise
        except Exception as exc:
            logger.error(
                "ingestion failed",
                extra={
                    "file_id": record.file_id,
                    "file_type": record.file_type.value,
                    "error_type": type(exc).__name__,
                },
            )
            await self._cleanup_version(scope, record)
            await self._repository.update_file_status(
                scope,
                file_id,
                FileStatus.FAILED,
                error="ingestion failed; see server logs",
            )
            return FileStatus.FAILED
        finally:
            await asyncio.to_thread(shutil.rmtree, temp_dir, True)
        return FileStatus.READY

    async def _get_record(self, file_id: str) -> FileRecord:
        # We need the trusted workspace before we can read the row; locate via a
        # dedicated unscoped lookup that returns the stored workspace_id.
        record = await self._repository.get_file_by_id(file_id)
        if record is None:
            raise IngestionError("file not found for ingestion")
        return record

    async def _ingest_record(
        self, record: FileRecord, scope: WorkspaceScope, temp_dir: Path
    ) -> None:
        data = await self._storage.read(record.storage_path)
        suffix = Path(record.file_name).suffix.lower()
        temp_path = temp_dir / f"source{suffix}"
        await asyncio.to_thread(temp_path.write_bytes, data)

        parser = self._parsers.for_type(record.file_type)
        parse_async = getattr(parser, "parse_async", None)
        if parse_async is not None:
            units = await parse_async(temp_path, file_name=record.file_name)
        else:
            units = await asyncio.to_thread(parser.parse, temp_path, file_name=record.file_name)
        if not units:
            raise IngestionError("parser returned no text")

        redacted_units = await asyncio.to_thread(self._redact_units, units)
        bundle = self._chunker.build(
            units=redacted_units,
            file_id=record.file_id,
            file_name=record.file_name,
            file_type=record.file_type,
            workspace_id=scope.workspace_id,
            version=record.version,
            status=DocumentStatus.DRAFT,
        )
        if not bundle.children:
            raise IngestionError("no searchable chunks produced")

        if self._settings.enable_contextual_enrichment:
            enriched: list[str] = []
            for chunk in bundle.children:
                context = f"Source: {chunk.file_name} {chunk.location_label()}."
                chunk.context_text = context
                enriched.append(f"{context}\n{chunk.text}")
            texts = enriched
        else:
            texts = [chunk.text for chunk in bundle.children]
        dense_vectors, sparse_vectors = await asyncio.gather(
            embed_in_batches(self._embedder, texts),
            self._sparse.encode_documents(texts),
        )
        if not dense_vectors or len(dense_vectors) != len(texts):
            raise IngestionError("embedding count mismatch")

        current = await self._repository.get_file_by_id(record.file_id)
        if current is None:
            raise IngestionError("file was deleted during ingestion")
        if current.version != record.version:
            raise IngestionError("file was replaced during ingestion")

        await self._store.ensure_collection(len(dense_vectors[0]))
        await self._store.supersede_older_versions(scope, record.file_id, record.version)
        await self._parents.supersede_file_version(scope, record.file_id, record.version)
        await self._store.delete_file_version(scope, record.file_id, record.version)
        await self._parents.delete_file_version(scope, record.file_id, record.version)

        await self._store.upsert_chunks(bundle.children, dense_vectors, sparse_vectors)
        await self._parents.upsert_parents(bundle.parents)

        await self._store.set_file_version_status(
            scope, record.file_id, record.version, DocumentStatus.PUBLISHED
        )
        await self._parents.set_file_version_status(
            scope, record.file_id, record.version, DocumentStatus.PUBLISHED
        )
        await self._repository.update_file_status(scope, record.file_id, FileStatus.READY)
        logger.info(
            "ingestion published",
            extra={
                "file_id": record.file_id,
                "file_type": record.file_type.value,
                "chunk_count": len(bundle.children),
                "parent_count": len(bundle.parents),
            },
        )

    def _redact_units(self, units: list):  # type: ignore[no-untyped-def]
        from dataclasses import replace

        return [replace(unit, text=self._redactor.redact(unit.text)) for unit in units]

    async def _cleanup_version(self, scope: WorkspaceScope, record: FileRecord) -> None:
        try:
            await self._store.delete_file_version(scope, record.file_id, record.version)
            await self._parents.delete_file_version(scope, record.file_id, record.version)
        except Exception as exc:
            logger.warning(
                "ingestion cleanup failed",
                extra={"file_id": record.file_id, "error_type": type(exc).__name__},
            )


def ensure_app_error(exc: Exception) -> AppError:
    if isinstance(exc, AppError):
        return exc
    return IngestionError("ingestion dependency failed")

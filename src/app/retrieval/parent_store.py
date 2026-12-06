"""Parent chunk storage. Children are searched; parents provide broader context."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol

import aiosqlite

from app.core.schemas import DocumentStatus, ParentChunk, WorkspaceScope


class ParentStore(Protocol):
    async def ensure_schema(self) -> None: ...

    async def upsert_parents(self, parents: list[ParentChunk]) -> None: ...

    async def get_parents(
        self, scope: WorkspaceScope, parent_ids: list[str]
    ) -> dict[str, str]: ...

    async def supersede_file_version(
        self, scope: WorkspaceScope, file_id: str, new_version: int
    ) -> None: ...

    async def set_file_version_status(
        self,
        scope: WorkspaceScope,
        file_id: str,
        version: int,
        status: DocumentStatus,
    ) -> None: ...

    async def delete_file_version(
        self, scope: WorkspaceScope, file_id: str, version: int
    ) -> None: ...

    async def delete_file(self, scope: WorkspaceScope, file_id: str) -> None: ...


class SQLiteParentStore:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)

    async def ensure_schema(self) -> None:
        await asyncio.to_thread(Path(self._db_path).parent.mkdir, parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    parent_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    file_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 1,
                    page INTEGER,
                    start_s REAL,
                    end_s REAL,
                    section_path TEXT,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_parent_scope "
                "ON parent_chunks(workspace_id, status, file_id)"
            )
            await db.commit()

    async def upsert_parents(self, parents: list[ParentChunk]) -> None:
        if not parents:
            return
        rows = [
            (
                p.parent_id,
                p.workspace_id,
                p.file_id,
                p.file_name,
                p.file_type.value,
                p.version,
                p.status.value,
                p.chunk_count,
                p.page,
                p.start_s,
                p.end_s,
                json.dumps(p.section_path) if p.section_path else None,
                p.text,
                p.created_at.isoformat(),
            )
            for p in parents
        ]
        async with aiosqlite.connect(self._db_path) as db:
            await db.executemany(
                """
                INSERT INTO parent_chunks (
                    parent_id, workspace_id, file_id, file_name, file_type, version,
                    status, chunk_count, page, start_s, end_s, section_path, text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(parent_id) DO UPDATE SET
                    status=excluded.status,
                    text=excluded.text,
                    chunk_count=excluded.chunk_count
                """,
                rows,
            )
            await db.commit()

    async def get_parents(
        self, scope: WorkspaceScope, parent_ids: list[str]
    ) -> dict[str, str]:
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        query = (
            "SELECT parent_id, text FROM parent_chunks "
            f"WHERE workspace_id = ? AND status = ? AND parent_id IN ({placeholders})"
        )
        params = [scope.workspace_id, DocumentStatus.PUBLISHED.value, *parent_ids]
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(query, params)
            rows = await cursor.fetchall()
            await cursor.close()
        return {str(row[0]): str(row[1]) for row in rows}

    async def supersede_file_version(
        self, scope: WorkspaceScope, file_id: str, new_version: int
    ) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE parent_chunks SET status = ? "
                "WHERE workspace_id = ? AND file_id = ? AND version < ?",
                (
                    DocumentStatus.SUPERSEDED.value,
                    scope.workspace_id,
                    file_id,
                    new_version,
                ),
            )
            await db.commit()

    async def set_file_version_status(
        self,
        scope: WorkspaceScope,
        file_id: str,
        version: int,
        status: DocumentStatus,
    ) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE parent_chunks SET status = ? "
                "WHERE workspace_id = ? AND file_id = ? AND version = ?",
                (status.value, scope.workspace_id, file_id, version),
            )
            await db.commit()

    async def delete_file_version(
        self, scope: WorkspaceScope, file_id: str, version: int
    ) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "DELETE FROM parent_chunks "
                "WHERE workspace_id = ? AND file_id = ? AND version = ?",
                (scope.workspace_id, file_id, version),
            )
            await db.commit()

    async def delete_file(self, scope: WorkspaceScope, file_id: str) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "DELETE FROM parent_chunks WHERE workspace_id = ? AND file_id = ?",
                (scope.workspace_id, file_id),
            )
            await db.commit()

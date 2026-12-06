"""SQLite metadata repository behind a small interface."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import aiosqlite

from app.core.schemas import (
    FileRecord,
    FileStatus,
    FileType,
    SessionRecord,
    WorkspaceScope,
    utcnow,
)


class Repository(Protocol):
    async def initialize(self) -> None: ...

    async def create_session(
        self, workspace_id: str, token_hash: str, ttl_hours: int
    ) -> SessionRecord: ...

    async def get_session_by_token_hash(self, token_hash: str) -> SessionRecord | None: ...

    async def create_or_get_file(self, record: FileRecord) -> tuple[FileRecord, bool]: ...

    async def get_file(self, scope: WorkspaceScope, file_id: str) -> FileRecord | None: ...

    async def get_file_by_id(self, file_id: str) -> FileRecord | None: ...

    async def find_file_by_hash(
        self, scope: WorkspaceScope, content_hash: str
    ) -> FileRecord | None: ...

    async def find_file_by_name(
        self, scope: WorkspaceScope, file_name: str
    ) -> FileRecord | None: ...

    async def list_files(self, scope: WorkspaceScope) -> list[FileRecord]: ...

    async def update_file_status(
        self,
        scope: WorkspaceScope,
        file_id: str,
        status: FileStatus,
        *,
        error: str | None = None,
    ) -> None: ...

    async def clear_error(self, scope: WorkspaceScope, file_id: str) -> None: ...

    async def replace_file_version(
        self,
        scope: WorkspaceScope,
        file_id: str,
        *,
        file_type: FileType,
        content_hash: str,
        size_bytes: int,
        storage_path: str,
        version: int,
    ) -> FileRecord: ...

    async def delete_file(self, scope: WorkspaceScope, file_id: str) -> None: ...

    async def ping(self) -> bool: ...


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()


def _row_to_file(row: aiosqlite.Row) -> FileRecord:
    return FileRecord(
        file_id=str(row["file_id"]),
        workspace_id=str(row["workspace_id"]),
        file_name=str(row["file_name"]),
        file_type=FileType(row["file_type"]),
        content_hash=str(row["content_hash"]),
        size_bytes=int(row["size_bytes"]),
        version=int(row["version"]),
        status=FileStatus(row["status"]),
        storage_path=str(row["storage_path"]),
        error=row["error"],
        created_at=datetime.fromisoformat(str(row["created_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )


class SQLiteRepository:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)

    async def initialize(self) -> None:
        await asyncio.to_thread(Path(self._db_path).parent.mkdir, parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    file_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    storage_path TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(workspace_id, content_hash)
                )
                """
            )
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_files_scope ON files(workspace_id, status)"
            )
            await db.commit()

    async def create_session(
        self, workspace_id: str, token_hash: str, ttl_hours: int
    ) -> SessionRecord:
        now = utcnow()
        record = SessionRecord(
            session_id=uuid.uuid4().hex,
            workspace_id=workspace_id,
            token_hash=token_hash,
            created_at=now,
            expires_at=now + timedelta(hours=ttl_hours),
        )
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "INSERT INTO sessions "
                "(session_id, workspace_id, token_hash, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record.session_id,
                    record.workspace_id,
                    record.token_hash,
                    _iso(record.created_at),
                    _iso(record.expires_at),
                ),
            )
            await db.commit()
        return record

    async def get_session_by_token_hash(self, token_hash: str) -> SessionRecord | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM sessions WHERE token_hash = ?", (token_hash,)
            )
            row = await cursor.fetchone()
            await cursor.close()
        if row is None:
            return None
        record = SessionRecord(
            session_id=str(row["session_id"]),
            workspace_id=str(row["workspace_id"]),
            token_hash=str(row["token_hash"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            expires_at=datetime.fromisoformat(str(row["expires_at"])),
        )
        if record.expires_at <= utcnow():
            return None
        return record

    async def create_or_get_file(self, record: FileRecord) -> tuple[FileRecord, bool]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                INSERT INTO files (
                    file_id, workspace_id, file_name, file_type, content_hash, size_bytes,
                    version, status, storage_path, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workspace_id, content_hash) DO NOTHING
                """,
                (
                    record.file_id,
                    record.workspace_id,
                    record.file_name,
                    record.file_type.value,
                    record.content_hash,
                    record.size_bytes,
                    record.version,
                    record.status.value,
                    record.storage_path,
                    record.error,
                    _iso(record.created_at),
                    _iso(record.updated_at),
                ),
            )
            inserted = cursor.rowcount == 1
            if inserted:
                await db.commit()
                return record, False
            existing_cursor = await db.execute(
                "SELECT * FROM files WHERE workspace_id = ? AND content_hash = ?",
                (record.workspace_id, record.content_hash),
            )
            row = await existing_cursor.fetchone()
            await existing_cursor.close()
            if row is None:
                raise RuntimeError("file insert conflict without an existing row")
            return _row_to_file(row), True

    async def get_file(self, scope: WorkspaceScope, file_id: str) -> FileRecord | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM files WHERE workspace_id = ? AND file_id = ?",
                (scope.workspace_id, file_id),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return _row_to_file(row) if row else None

    async def get_file_by_id(self, file_id: str) -> FileRecord | None:
        """Internal ingestion lookup; use only the returned trusted workspace."""

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM files WHERE file_id = ?", (file_id,))
            row = await cursor.fetchone()
            await cursor.close()
        return _row_to_file(row) if row else None

    async def list_files(self, scope: WorkspaceScope) -> list[FileRecord]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM files WHERE workspace_id = ? AND status != ? "
                "ORDER BY created_at DESC",
                (scope.workspace_id, FileStatus.DELETED.value),
            )
            rows = await cursor.fetchall()
            await cursor.close()
        return [_row_to_file(row) for row in rows]

    async def find_file_by_hash(
        self, scope: WorkspaceScope, content_hash: str
    ) -> FileRecord | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM files WHERE workspace_id = ? AND content_hash = ?",
                (scope.workspace_id, content_hash),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return _row_to_file(row) if row else None

    async def find_file_by_name(
        self, scope: WorkspaceScope, file_name: str
    ) -> FileRecord | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM files WHERE workspace_id = ? AND file_name = ? "
                "AND status != ? ORDER BY version DESC LIMIT 1",
                (scope.workspace_id, file_name, FileStatus.DELETED.value),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return _row_to_file(row) if row else None

    async def update_file_status(
        self,
        scope: WorkspaceScope,
        file_id: str,
        status: FileStatus,
        *,
        error: str | None = None,
    ) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE files SET status = ?, error = ?, updated_at = ? "
                "WHERE workspace_id = ? AND file_id = ?",
                (status.value, error, _iso(utcnow()), scope.workspace_id, file_id),
            )
            await db.commit()

    async def clear_error(self, scope: WorkspaceScope, file_id: str) -> None:
        await self.update_file_status(scope, file_id, FileStatus.PENDING, error=None)

    async def replace_file_version(
        self,
        scope: WorkspaceScope,
        file_id: str,
        *,
        file_type: FileType,
        content_hash: str,
        size_bytes: int,
        storage_path: str,
        version: int,
    ) -> FileRecord:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "UPDATE files SET file_type = ?, content_hash = ?, size_bytes = ?, "
                "storage_path = ?, version = ?, status = ?, error = NULL, updated_at = ? "
                "WHERE workspace_id = ? AND file_id = ?",
                (
                    file_type.value,
                    content_hash,
                    size_bytes,
                    storage_path,
                    version,
                    FileStatus.PENDING.value,
                    _iso(utcnow()),
                    scope.workspace_id,
                    file_id,
                ),
            )
            await db.commit()
        record = await self.get_file(scope, file_id)
        if record is None:
            raise RuntimeError("file version update targeted a missing row")
        return record

    async def delete_file(self, scope: WorkspaceScope, file_id: str) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                "DELETE FROM files WHERE workspace_id = ? AND file_id = ?",
                (scope.workspace_id, file_id),
            )
            await db.commit()

    async def ping(self) -> bool:
        try:
            async with aiosqlite.connect(self._db_path) as db:
                await db.execute("SELECT 1")
            return True
        except Exception:
            return False



def session_to_json(record: SessionRecord) -> str:
    return json.dumps(record.model_dump(mode="json"))

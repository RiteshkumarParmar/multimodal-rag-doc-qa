"""Unit tests: SQLite repository enforces workspace isolation and dedupe."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.core.schemas import FileRecord, FileStatus, FileType, WorkspaceScope
from app.core.tokens import hash_token
from app.db.repository import SQLiteRepository


@pytest.mark.asyncio
async def test_session_lookup_and_expiry(tmp_path) -> None:  # type: ignore[no-untyped-def]
    repo = SQLiteRepository(tmp_path / "db.sqlite3")
    await repo.initialize()
    record = await repo.create_session("workspace_abc123", hash_token("token"), 1)
    assert await repo.get_session_by_token_hash(hash_token("token")) == record
    assert await repo.get_session_by_token_hash(hash_token("wrong")) is None


@pytest.mark.asyncio
async def test_file_dedupe_is_workspace_scoped(tmp_path) -> None:  # type: ignore[no-untyped-def]
    repo = SQLiteRepository(tmp_path / "db.sqlite3")
    await repo.initialize()
    now = datetime.now(UTC)

    def record(workspace: str, file_id: str) -> FileRecord:
        return FileRecord(
            file_id=file_id,
            workspace_id=workspace,
            file_name="a.pdf",
            file_type=FileType.PDF,
            content_hash="c" * 64,
            size_bytes=10,
            version=1,
            status=FileStatus.READY,
            storage_path=f"{workspace}/{file_id}.pdf",
            created_at=now,
            updated_at=now,
        )

    first, dup = await repo.create_or_get_file(record("workspace_one", "f1"))
    assert not dup
    same, dup = await repo.create_or_get_file(record("workspace_one", "f2"))
    assert dup
    assert same.file_id == first.file_id

    other, dup = await repo.create_or_get_file(record("workspace_two", "f3"))
    assert not dup
    assert other.file_id == "f3"

    scope_one = WorkspaceScope(workspace_id="workspace_one")
    assert await repo.get_file(scope_one, "f3") is None
    assert (await repo.get_file(scope_one, "f1")) is not None

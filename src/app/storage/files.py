"""Local disk original storage behind an interface."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class StoredBytes:
    relative_path: str
    size_bytes: int
    content_hash: str


class FileStorage(Protocol):
    async def write(
        self, *, workspace_id: str, file_id: str, file_name: str, data: bytes
    ) -> StoredBytes: ...

    async def read(self, relative_path: str) -> bytes: ...

    async def delete(self, relative_path: str) -> None: ...


class LocalFileStorage:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, relative_path: str) -> Path:
        candidate = (self._root / relative_path).resolve()
        if not candidate.is_relative_to(self._root):
            raise ValueError("storage path escaped the root")
        return candidate

    async def write(
        self, *, workspace_id: str, file_id: str, file_name: str, data: bytes
    ) -> StoredBytes:
        suffix = Path(file_name).suffix.lower()
        relative = f"{workspace_id}/{file_id}{suffix}"
        path = self._resolve(relative)
        await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_bytes, data)
        digest = hashlib.sha256(data).hexdigest()
        return StoredBytes(
            relative_path=relative,
            size_bytes=len(data),
            content_hash=digest,
        )

    async def read(self, relative_path: str) -> bytes:
        path = self._resolve(relative_path)
        return await asyncio.to_thread(path.read_bytes)

    async def delete(self, relative_path: str) -> None:
        path = self._resolve(relative_path)
        if path.exists():
            await asyncio.to_thread(path.unlink)


def new_file_id() -> str:
    return uuid.uuid4().hex

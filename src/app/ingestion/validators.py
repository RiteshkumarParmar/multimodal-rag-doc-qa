"""Upload validation: names, extensions, magic bytes, size. Fail closed."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.errors import UploadRejectedError
from app.core.schemas import FileType

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ ()\-]+")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

_EXTENSIONS: dict[str, FileType] = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
    ".png": FileType.IMAGE,
    ".jpg": FileType.IMAGE,
    ".jpeg": FileType.IMAGE,
    ".mp4": FileType.VIDEO,
    ".mov": FileType.VIDEO,
    ".webm": FileType.VIDEO,
}

_MAGIC: dict[FileType, tuple[bytes, ...]] = {
    FileType.PDF: (b"%PDF-",),
    FileType.DOCX: (b"PK\x03\x04",),
    FileType.IMAGE: (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"),
}


def sanitize_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    base = _CONTROL.sub("", base).strip().strip(".")
    base = _SAFE_NAME.sub("_", base)
    if not base or base in {".", ".."}:
        raise UploadRejectedError("invalid file name")
    if len(base) > 200:
        stem = Path(base).stem[:160]
        base = f"{stem}{Path(base).suffix}"
    return base


def file_type_for_name(name: str, allowed: set[str]) -> FileType:
    suffix = Path(name).suffix.lower()
    if suffix not in allowed:
        raise UploadRejectedError("file extension is not allowed")
    file_type = _EXTENSIONS.get(suffix)
    if file_type is None:
        raise UploadRejectedError("unsupported file type")
    return file_type


def validate_magic(head: bytes, file_type: FileType) -> None:
    if file_type is FileType.VIDEO:
        if not (
            (len(head) >= 12 and head[4:8] == b"ftyp")
            or head.startswith(b"\x1a\x45\xdf\xa3")
        ):
            raise UploadRejectedError("file content does not match a video container")
        return
    signatures = _MAGIC.get(file_type, ())
    if not any(head.startswith(signature) for signature in signatures):
        raise UploadRejectedError("file content does not match its extension")


def validate_size(size: int, max_bytes: int) -> None:
    if size <= 0:
        raise UploadRejectedError("empty file")
    if size > max_bytes:
        raise UploadRejectedError("file exceeds the upload size limit")

"""Upload admission control: names, extension, magic bytes and hard size limit."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import UploadRejectedError
from app.core.schemas import FileType
from app.ingestion.mime import validate_mime
from app.ingestion.validators import (
    file_type_for_name,
    sanitize_filename,
    validate_magic,
    validate_size,
)


def enforce_upload(
    *,
    filename: str,
    data: bytes,
    settings: Settings,
) -> tuple[str, FileType]:
    safe_name = sanitize_filename(filename)
    file_type = file_type_for_name(safe_name, settings.allowed_extensions_set)
    validate_size(len(data), settings.max_upload_bytes)
    validate_magic(data[:32], file_type)
    validate_mime(data, file_type)
    if len(data) > settings.max_upload_bytes:
        raise UploadRejectedError("file exceeds the upload size limit")
    return safe_name, file_type

"""Real content-type detection with libmagic, independent of the file extension."""

from __future__ import annotations

import io
import warnings
import zipfile

from app.core.errors import UploadRejectedError
from app.core.schemas import FileType

_EXPECTED_MIME: dict[FileType, set[str]] = {
    FileType.PDF: {"application/pdf"},
    FileType.DOCX: {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/x-zip-compressed",
    },
    FileType.IMAGE: {"image/png", "image/jpeg"},
    FileType.VIDEO: {
        "video/mp4",
        "video/quicktime",
        "video/webm",
        "application/octet-stream",
    },
}


def _magic_module():  # type: ignore[no-untyped-def]
    # python-magic-bin (Windows) emits an unrelated SyntaxWarning on import.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        import magic

    return magic


def detect_mime(data: bytes) -> str:
    """Return a libmagic MIME type for the supplied bytes. Fail closed."""

    if not data:
        raise UploadRejectedError("empty file")
    try:
        mime = _magic_module().from_buffer(data[:8192], mime=True)
    except Exception as exc:
        raise UploadRejectedError("could not verify file content type") from exc
    if not isinstance(mime, str) or not mime:
        raise UploadRejectedError("could not verify file content type")
    return mime.lower()


def _validate_docx_archive(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
    except (zipfile.BadZipFile, OSError) as exc:
        raise UploadRejectedError("file content does not match a DOCX archive") from exc
    if "[Content_Types].xml" not in names or "word/document.xml" not in names:
        raise UploadRejectedError("file content does not match a DOCX archive")


def validate_mime(data: bytes, file_type: FileType) -> str:
    """Verify the real MIME type is consistent with the claimed extension."""

    mime = detect_mime(data)
    if mime not in _EXPECTED_MIME[file_type]:
        raise UploadRejectedError("file content does not match its extension")
    if file_type is FileType.DOCX:
        _validate_docx_archive(data)
    return mime

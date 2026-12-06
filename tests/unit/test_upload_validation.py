"""Unit tests: upload validation rejects traversal, wrong magic and oversize files."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.core.errors import UploadRejectedError
from app.ingestion.validators import sanitize_filename
from app.security.upload_limits import enforce_upload


def settings(**overrides) -> Settings:  # type: ignore[no-untyped-def]
    return Settings(max_upload_mb=1, **overrides)


def test_filename_traversal_is_removed() -> None:
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename(r"..\..\secret.docx") == "secret.docx"


def test_disallowed_extension_is_rejected() -> None:
    with pytest.raises(UploadRejectedError):
        enforce_upload(filename="payload.exe", data=b"MZ....", settings=settings())


def test_magic_must_match_extension() -> None:
    with pytest.raises(UploadRejectedError):
        enforce_upload(
            filename="fake.pdf", data=b"not a pdf at all", settings=settings()
        )


def test_oversize_is_rejected() -> None:
    with pytest.raises(UploadRejectedError):
        enforce_upload(
            filename="big.pdf",
            data=b"%PDF-" + b"x" * (1024 * 1024 + 1),
            settings=settings(),
        )


def test_valid_pdf_is_accepted_and_named_safely() -> None:
    name, file_type = enforce_upload(
        filename="handbook.pdf", data=b"%PDF-1.4\ncontent\n", settings=settings()
    )
    assert name == "handbook.pdf"
    assert file_type.value == "pdf"

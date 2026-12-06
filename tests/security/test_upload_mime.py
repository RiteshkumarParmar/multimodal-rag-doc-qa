"""Security tests: real MIME checks reject mislabelled uploads."""

from __future__ import annotations

import io
import zipfile

import pytest

from app.core.errors import UploadRejectedError
from app.core.schemas import FileType
from app.ingestion.mime import validate_mime
from tests.conftest import create_session, running_app


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _zip_bytes(names: list[str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, "synthetic")
    return buffer.getvalue()


def test_executable_named_pdf_is_rejected() -> None:
    with pytest.raises(UploadRejectedError):
        validate_mime(b"MZ\x90\x00" + b"\x00" * 128, FileType.PDF)


def test_zip_without_docx_parts_is_rejected() -> None:
    with pytest.raises(UploadRejectedError):
        validate_mime(_zip_bytes(["hello.txt"]), FileType.DOCX)


def test_minimal_docx_archive_is_accepted() -> None:
    data = _zip_bytes(["[Content_Types].xml", "word/document.xml"])
    assert validate_mime(data, FileType.DOCX) in {
        "application/zip",
        "application/x-zip-compressed",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_api_rejects_pdf_that_is_an_executable(tmp_path) -> None:  # type: ignore[no-untyped-def]
    async with running_app(tmp_path) as h:
        token, _ = await create_session(h.client)
        response = await h.client.post(
            "/files",
            headers=auth(token),
            files={
                "file": (
                    "invoice.pdf",
                    b"MZ\x90\x00" + b"\x00" * 128,
                    "application/pdf",
                )
            },
        )
        assert response.status_code == 413
        assert response.json()["code"] == "upload_rejected"
        assert (await h.client.get("/files", headers=auth(token))).json()["files"] == []

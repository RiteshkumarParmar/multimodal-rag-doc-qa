"""File upload and status endpoints. All lookups are workspace-scoped."""

from __future__ import annotations

import hashlib
import mimetypes
from pathlib import Path

from fastapi import APIRouter, File, Header, Response, UploadFile, status

from app.api.dependencies import ContainerDep, ScopeDep
from app.core.errors import NotFoundError, UploadRejectedError
from app.core.schemas import (
    FileListResponse,
    FileRecord,
    FileResponse,
    FileStatus,
    UploadResponse,
    utcnow,
)
from app.security.upload_limits import enforce_upload
from app.storage.files import new_file_id

router = APIRouter(tags=["files"])


def _file_response(record: FileRecord) -> FileResponse:
    return FileResponse(
        file_id=record.file_id,
        file_name=record.file_name,
        file_type=record.file_type,
        status=record.status,
        version=record.version,
        size_bytes=record.size_bytes,
        error=record.error,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.post("/files", response_model=UploadResponse, status_code=202)
async def upload_file(
    container: ContainerDep,
    scope: ScopeDep,
    file: UploadFile = File(...),
) -> UploadResponse:
    data = await file.read(container.settings.max_upload_bytes + 1)
    if len(data) > container.settings.max_upload_bytes:
        raise UploadRejectedError("file exceeds the upload size limit")
    safe_name, file_type = enforce_upload(
        filename=file.filename or "",
        data=data,
        settings=container.settings,
    )
    if container.settings.enable_virus_scan_hook:
        # Optional hook point: real scanner can be wired behind this interface.
        # Default is disabled; when enabled without a scanner implementation we fail closed.
        raise UploadRejectedError("virus scan hook is enabled but no scanner is configured")
    content_hash = hashlib.sha256(data).hexdigest()

    existing = await container.repository.find_file_by_hash(scope, content_hash)
    if existing is not None and existing.status is not FileStatus.FAILED:
        return UploadResponse(
            file_id=existing.file_id,
            file_name=existing.file_name,
            status=existing.status,
            version=existing.version,
            duplicate=True,
        )

    if existing is not None:
        await container.repository.clear_error(scope, existing.file_id)
        await container.runner.submit(container.pipeline.ingest(existing.file_id))
        refreshed = await container.repository.get_file(scope, existing.file_id)
        return UploadResponse(
            file_id=existing.file_id,
            file_name=existing.file_name,
            status=(refreshed or existing).status,
            version=existing.version,
            duplicate=True,
        )

    same_name = await container.repository.find_file_by_name(scope, safe_name)
    if same_name is not None:
        stored = await container.storage.write(
            workspace_id=scope.workspace_id,
            file_id=same_name.file_id,
            file_name=safe_name,
            data=data,
        )
        updated = await container.repository.replace_file_version(
            scope,
            same_name.file_id,
            file_type=file_type,
            content_hash=stored.content_hash,
            size_bytes=stored.size_bytes,
            storage_path=stored.relative_path,
            version=same_name.version + 1,
        )
        await container.runner.submit(container.pipeline.ingest(updated.file_id))
        refreshed = await container.repository.get_file(scope, updated.file_id)
        return UploadResponse(
            file_id=updated.file_id,
            file_name=updated.file_name,
            status=(refreshed or updated).status,
            version=updated.version,
            duplicate=False,
        )

    file_id = new_file_id()
    stored = await container.storage.write(
        workspace_id=scope.workspace_id,
        file_id=file_id,
        file_name=safe_name,
        data=data,
    )
    now = utcnow()
    record = FileRecord(
        file_id=file_id,
        workspace_id=scope.workspace_id,
        file_name=safe_name,
        file_type=file_type,
        content_hash=stored.content_hash,
        size_bytes=stored.size_bytes,
        version=1,
        status=FileStatus.PENDING,
        storage_path=stored.relative_path,
        created_at=now,
        updated_at=now,
    )
    saved, duplicate = await container.repository.create_or_get_file(record)
    if duplicate:
        await container.storage.delete(stored.relative_path)
    await container.runner.submit(container.pipeline.ingest(saved.file_id))
    refreshed = await container.repository.get_file(scope, saved.file_id)
    return UploadResponse(
        file_id=saved.file_id,
        file_name=saved.file_name,
        status=(refreshed or saved).status,
        version=saved.version,
        duplicate=duplicate,
    )


@router.get("/files", response_model=FileListResponse)
async def list_files(container: ContainerDep, scope: ScopeDep) -> FileListResponse:
    records = await container.repository.list_files(scope)
    return FileListResponse(files=[_file_response(record) for record in records])


@router.get("/files/{file_id}", response_model=FileResponse)
async def get_file(
    container: ContainerDep, scope: ScopeDep, file_id: str
) -> FileResponse:
    record = await container.repository.get_file(scope, file_id)
    if record is None:
        raise NotFoundError("file not found")
    return _file_response(record)


@router.delete("/files/{file_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_file(
    container: ContainerDep, scope: ScopeDep, file_id: str
) -> Response:
    record = await container.repository.get_file(scope, file_id)
    if record is None:
        raise NotFoundError("file not found")

    await container.store.delete_file(scope, file_id)
    await container.parents.delete_file(scope, file_id)
    await container.storage.delete(record.storage_path)
    await container.repository.delete_file(scope, file_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/files/{file_id}/content")
async def get_file_content(
    container: ContainerDep,
    scope: ScopeDep,
    file_id: str,
    range_header: str | None = Header(default=None, alias="Range"),
) -> Response:
    record = await container.repository.get_file(scope, file_id)
    if record is None:
        raise NotFoundError("file not found")
    data = await container.storage.read(record.storage_path)
    media_type = mimetypes.guess_type(record.file_name)[0] or "application/octet-stream"
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'inline; filename="{Path(record.file_name).name}"',
    }

    if range_header and range_header.startswith("bytes="):
        try:
            start_text, end_text = range_header.removeprefix("bytes=").split("-", 1)
            start = int(start_text) if start_text else 0
            end = int(end_text) if end_text else len(data) - 1
        except ValueError:
            start, end = 0, len(data) - 1
        start = max(0, min(start, len(data) - 1))
        end = max(start, min(end, len(data) - 1))
        chunk = data[start : end + 1]
        headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
        return Response(
            content=chunk,
            status_code=206,
            media_type=media_type,
            headers=headers,
        )

    return Response(content=data, media_type=media_type, headers=headers)

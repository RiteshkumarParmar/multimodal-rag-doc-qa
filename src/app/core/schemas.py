"""Pydantic v2 contracts shared by ingestion, retrieval, generation and the API."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def utcnow() -> datetime:
    return datetime.now(UTC)


class FileType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    IMAGE = "image"
    VIDEO = "video"


class DocumentStatus(StrEnum):
    PUBLISHED = "published"
    DRAFT = "draft"
    SUPERSEDED = "superseded"
    DELETED = "deleted"


class FileStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    DELETED = "deleted"


class WorkspaceScope(BaseModel):
    """Server-issued tenant scope. Never construct from request/model/evidence text."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str

    @field_validator("workspace_id")
    @classmethod
    def _valid_workspace(cls, value: str) -> str:
        value = value.strip()
        if not WORKSPACE_ID_RE.fullmatch(value):
            raise ValueError("invalid workspace id")
        return value


class Chunk(BaseModel):
    """Searchable child chunk, stored as a Qdrant payload."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=8, max_length=64)
    parent_id: str | None = None
    file_id: str
    file_name: str
    file_type: FileType
    workspace_id: str
    version: int = Field(ge=1)
    status: DocumentStatus = DocumentStatus.DRAFT
    page: int | None = Field(default=None, ge=1)
    start_s: float | None = Field(default=None, ge=0)
    end_s: float | None = Field(default=None, ge=0)
    bbox: list[float] | None = None
    frame_ts: float | None = Field(default=None, ge=0)
    section_path: list[str] | None = None
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    asr_confidence: float | None = Field(default=None, ge=0, le=1)
    content_hash: str = Field(min_length=8)
    text: str = Field(min_length=1)
    context_text: str | None = None
    created_at: datetime = Field(default_factory=utcnow)

    def location_label(self) -> str:
        if self.page is not None:
            return f"page {self.page}"
        if self.start_s is not None and self.end_s is not None:
            return f"{format_timestamp(self.start_s)}-{format_timestamp(self.end_s)}"
        if self.start_s is not None:
            return format_timestamp(self.start_s)
        if self.section_path:
            return " > ".join(self.section_path)
        if self.bbox is not None:
            return "image region"
        return "document"

    def is_low_confidence(self, ocr_threshold: float, asr_threshold: float) -> bool:
        if self.ocr_confidence is not None and self.ocr_confidence < ocr_threshold:
            return True
        return self.asr_confidence is not None and self.asr_confidence < asr_threshold


class ParentChunk(BaseModel):
    """Context parent stored outside Qdrant and returned with child hits."""

    parent_id: str
    workspace_id: str
    file_id: str
    file_name: str
    file_type: FileType
    version: int
    status: DocumentStatus
    chunk_count: int = 1
    page: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    section_path: list[str] | None = None
    text: str
    created_at: datetime = Field(default_factory=utcnow)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    first_stage_score: float | None = None
    source: Literal["hybrid", "rewrite", "reranked"] = "hybrid"
    parent_text: str | None = None


class FileRecord(BaseModel):
    file_id: str
    workspace_id: str
    file_name: str
    file_type: FileType
    content_hash: str
    size_bytes: int
    version: int = 1
    status: FileStatus = FileStatus.PENDING
    storage_path: str
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class SessionRecord(BaseModel):
    session_id: str
    workspace_id: str
    token_hash: str
    created_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime


class SessionResponse(BaseModel):
    session_token: str
    workspace_id: str
    expires_at: datetime


class UploadResponse(BaseModel):
    file_id: str
    file_name: str
    status: FileStatus
    version: int
    duplicate: bool = False


class FileResponse(BaseModel):
    file_id: str
    file_name: str
    file_type: FileType
    status: FileStatus
    version: int
    size_bytes: int
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class AskRequest(BaseModel):
    """Deliberately has no workspace_id: scope comes only from the session."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=2, max_length=4000)
    file_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_citation(
    *,
    file_name: str,
    file_type: FileType,
    page: int | None,
    section_path: list[str] | None,
    location: str,
) -> str:
    """Human-readable citation: PDF page, DOCX heading path, video timestamp, then fallback."""

    if file_type is FileType.PDF and page is not None:
        return f"{file_name} p.{page}"
    if file_type is FileType.DOCX and section_path:
        return " > ".join(section_path)
    if file_type is FileType.VIDEO:
        return f"{file_name} {location}"
    return f"{file_name} {location}"


class Citation(BaseModel):
    chunk_id: str
    file_id: str
    file_name: str
    file_type: FileType
    location: str
    label: str = ""
    page: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    section_path: list[str] | None = None
    bbox: list[float] | None = None
    low_confidence: bool = False
    excerpt: str | None = None


class AnswerResponse(BaseModel):
    answer: str
    insufficient_evidence: bool
    citations: list[Citation] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None
    low_confidence_sources: list[str] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)
    latency_ms: int
    request_id: str


class Claim(BaseModel):
    """One material claim and the evidence chunk IDs the model says support it."""

    text: str = Field(min_length=1)
    source_chunk_ids: list[str] = Field(default_factory=list)


class SupportAnswer(BaseModel):
    """Structured LLM output. Claim source IDs are validated in plain code."""

    answer: str
    claims: list[Claim] = Field(default_factory=list)
    outcome: Literal["answered", "abstained"] = "answered"


class ClaimCheckResult(BaseModel):
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    checked: bool = True


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    components: dict[str, str]


class FileListResponse(BaseModel):
    files: list[FileResponse]


class ErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class TriageResult(BaseModel):
    intent: Literal["lookup", "summary", "comparison", "other"] = "lookup"
    strategy: Literal["read_only_search", "read_only_search_expanded"] = "read_only_search"
    top_k: int = 8
    reason: str = "safe default"
    injection_score: float = Field(default=0.0, ge=0.0, le=1.0)
    in_scope_score: float = Field(default=1.0, ge=0.0, le=1.0)
    intent_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    decision: Literal["allow", "block_injection", "decline_out_of_scope", "clarify"] = "allow"


def chunk_payload(chunk: Chunk) -> dict[str, Any]:
    """Qdrant-safe payload representation (datetimes become ISO strings)."""

    return chunk.model_dump(mode="json")

"""Deterministic parent/child chunking with location metadata."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.schemas import Chunk, DocumentStatus, FileType, ParentChunk
from app.ingestion.parsers.base import ParsedUnit, clean_text


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_id(*parts: object) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]


@dataclass
class ChunkBundle:
    children: list[Chunk] = field(default_factory=list)
    parents: list[ParentChunk] = field(default_factory=list)


class Chunker:
    def __init__(
        self,
        *,
        parent_size: int = 1600,
        child_size: int = 400,
        child_overlap: int = 50,
    ) -> None:
        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size,
            chunk_overlap=0,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_size,
            chunk_overlap=child_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def build(
        self,
        *,
        units: list[ParsedUnit],
        file_id: str,
        file_name: str,
        file_type: FileType,
        workspace_id: str,
        version: int,
        status: DocumentStatus = DocumentStatus.DRAFT,
    ) -> ChunkBundle:
        bundle = ChunkBundle()
        now = datetime.now(UTC)
        for unit_ordinal, unit in enumerate(units):
            text = clean_text(unit.text)
            if not text:
                continue
            parent_texts = [
                p for p in self._parent_splitter.split_text(text) if p.strip()
            ]
            for parent_ordinal, parent_text in enumerate(parent_texts):
                parent_hash = content_hash(parent_text)
                parent_id = stable_id(
                    "parent",
                    file_id,
                    version,
                    unit_ordinal,
                    parent_ordinal,
                    parent_hash,
                )
                children_texts = [
                    c for c in self._child_splitter.split_text(parent_text) if c.strip()
                ]
                if not children_texts:
                    continue
                bundle.parents.append(
                    ParentChunk(
                        parent_id=parent_id,
                        workspace_id=workspace_id,
                        file_id=file_id,
                        file_name=file_name,
                        file_type=file_type,
                        version=version,
                        status=status,
                        chunk_count=len(children_texts),
                        page=unit.page,
                        start_s=unit.start_s,
                        end_s=unit.end_s,
                        section_path=unit.section_path or None,
                        text=parent_text,
                        created_at=now,
                    )
                )
                for child_ordinal, child_text in enumerate(children_texts):
                    child_hash = content_hash(child_text)
                    chunk_id = stable_id(
                        "child",
                        parent_id,
                        child_ordinal,
                        child_hash,
                    )
                    bundle.children.append(
                        Chunk(
                            chunk_id=chunk_id,
                            parent_id=parent_id,
                            file_id=file_id,
                            file_name=file_name,
                            file_type=file_type,
                            workspace_id=workspace_id,
                            version=version,
                            status=status,
                            page=unit.page,
                            start_s=unit.start_s,
                            end_s=unit.end_s,
                            bbox=unit.bbox,
                            frame_ts=unit.frame_ts,
                            section_path=unit.section_path or None,
                            ocr_confidence=unit.ocr_confidence,
                            asr_confidence=unit.asr_confidence,
                            content_hash=child_hash,
                            text=child_text,
                            context_text=None,
                            created_at=now,
                        )
                    )
        return bundle

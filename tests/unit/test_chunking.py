"""Unit tests: chunk determinism, hierarchy and metadata preservation."""

from __future__ import annotations

from app.core.schemas import DocumentStatus, FileType
from app.ingestion.chunking import Chunker
from app.ingestion.parsers.base import ParsedUnit


def build(version: int = 1):
    chunker = Chunker(parent_size=300, child_size=120, child_overlap=20)
    units = [
        ParsedUnit(
            text="Warranty section. " * 30,
            page=2,
            section_path=["Terms", "Warranty"],
            ocr_confidence=0.42,
        ),
        ParsedUnit(
            text="Video transcript about the fictional product. " * 20,
            start_s=1.5,
            end_s=4.0,
            asr_confidence=0.5,
        ),
    ]
    return chunker.build(
        units=units,
        file_id="file1",
        file_name="handbook.pdf",
        file_type=FileType.PDF,
        workspace_id="workspace_abc123",
        version=version,
        status=DocumentStatus.DRAFT,
    )


def test_chunk_ids_are_deterministic() -> None:
    first = build()
    second = build()
    assert [c.chunk_id for c in first.children] == [c.chunk_id for c in second.children]
    assert [p.parent_id for p in first.parents] == [p.parent_id for p in second.parents]


def test_children_point_to_parents_and_inherit_location() -> None:
    bundle = build()
    parent_ids = {parent.parent_id for parent in bundle.parents}
    assert bundle.children
    for child in bundle.children:
        assert child.parent_id in parent_ids
        assert child.status is DocumentStatus.DRAFT
        assert child.workspace_id == "workspace_abc123"
    assert any(child.page == 2 for child in bundle.children)
    assert any(child.start_s == 1.5 for child in bundle.children)
    assert any(child.ocr_confidence == 0.42 for child in bundle.children)
    assert any(child.asr_confidence == 0.5 for child in bundle.children)


def test_version_changes_ids() -> None:
    first = build(version=1)
    second = build(version=2)
    assert first.children[0].chunk_id != second.children[0].chunk_id


def test_empty_text_is_skipped() -> None:
    chunker = Chunker()
    bundle = chunker.build(
        units=[ParsedUnit(text="   \n  ")],
        file_id="f",
        file_name="x.pdf",
        file_type=FileType.PDF,
        workspace_id="workspace_abc123",
        version=1,
    )
    assert bundle.children == []
    assert bundle.parents == []

"""Unit tests: citation label formatting for PDF pages and DOCX sections."""

from __future__ import annotations

from app.core.schemas import FileType, format_citation


def test_pdf_citation_uses_page() -> None:
    label = format_citation(
        file_name="handbook.pdf",
        file_type=FileType.PDF,
        page=4,
        section_path=None,
        location="page 4",
    )
    assert label == "handbook.pdf p.4"


def test_docx_citation_uses_heading_path() -> None:
    label = format_citation(
        file_name="policy.docx",
        file_type=FileType.DOCX,
        page=None,
        section_path=["Section A", "B"],
        location="Section A > B",
    )
    assert label == "Section A > B"


def test_fallback_citation_is_explicit() -> None:
    label = format_citation(
        file_name="scan.pdf",
        file_type=FileType.PDF,
        page=None,
        section_path=None,
        location="document",
    )
    assert label == "scan.pdf document"

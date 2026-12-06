"""DOCX parsing with heading-derived section paths and table text."""

from __future__ import annotations

from pathlib import Path

from app.core.errors import IngestionError
from app.core.schemas import FileType
from app.ingestion.parsers.base import ParsedUnit


class DOCXParser:
    file_type = FileType.DOCX

    def parse(self, path: Path, *, file_name: str) -> list[ParsedUnit]:
        try:
            import docx
        except ImportError as exc:
            raise IngestionError("python-docx is not installed") from exc

        try:
            document = docx.Document(str(path))
        except Exception as exc:
            raise IngestionError("could not open DOCX") from exc

        units: list[ParsedUnit] = []
        sections: list[str] = []
        buffer: list[str] = []

        def flush() -> None:
            text = "\n".join(part for part in buffer if part.strip())
            if text.strip():
                units.append(ParsedUnit(text=text, section_path=list(sections)))
            buffer.clear()

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name or "") if paragraph.style else ""
            if style.lower().startswith("heading"):
                flush()
                try:
                    level = int(style.split()[-1])
                except (ValueError, IndexError):
                    level = 1
                sections[:] = sections[: max(level - 1, 0)]
                sections.append(text)
            else:
                buffer.append(text)

        for table in document.tables:
            rows: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    rows.append(" | ".join(cells))
            if rows:
                flush()
                units.append(
                    ParsedUnit(text="\n".join(rows), section_path=list(sections))
                )

        flush()
        if not units:
            raise IngestionError("DOCX contains no extractable text")
        return units

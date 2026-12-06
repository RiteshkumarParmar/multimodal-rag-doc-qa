"""PDF parsing with PyMuPDF, OCR fallback for scanned/no-text pages."""

from __future__ import annotations

from pathlib import Path

from app.core.errors import IngestionError
from app.core.schemas import FileType
from app.ingestion.parsers.base import ParsedUnit
from app.ingestion.parsers.image import extract_ocr_regions


class PDFParser:
    file_type = FileType.PDF

    def __init__(self, *, min_text_chars: int = 40, ocr_dpi: int = 200) -> None:
        self._min_text_chars = min_text_chars
        self._ocr_dpi = ocr_dpi

    def parse(self, path: Path, *, file_name: str) -> list[ParsedUnit]:
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise IngestionError("PyMuPDF is not installed") from exc

        units: list[ParsedUnit] = []
        try:
            document = fitz.open(path)
        except Exception as exc:
            raise IngestionError("could not open PDF") from exc
        with document:
            for page_index, page in enumerate(document, start=1):
                texts: list[str] = []
                page_units: list[ParsedUnit] = []
                for block in page.get_text("blocks"):
                    if len(block) < 7 or int(block[6]) != 0:
                        continue
                    block_text = str(block[4]).strip()
                    if not block_text:
                        continue
                    texts.append(block_text)
                    page_units.append(
                        ParsedUnit(
                            text=block_text,
                            page=page_index,
                            bbox=[
                                float(block[0]),
                                float(block[1]),
                                float(block[2]),
                                float(block[3]),
                            ],
                        )
                    )
                if sum(len(t) for t in texts) >= self._min_text_chars:
                    units.extend(page_units)
                    continue
                # Scanned / no-text page: route through OCR.
                units.extend(self._ocr_page(page, page_index))

        if not any(unit.text.strip() for unit in units):
            raise IngestionError("PDF contains no extractable text")
        return units

    def _ocr_page(self, page, page_index: int) -> list[ParsedUnit]:  # type: ignore[no-untyped-def]
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise IngestionError("OCR dependencies are not installed") from exc

        pixmap = page.get_pixmap(dpi=self._ocr_dpi)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        image = ImageOps.autocontrast(ImageOps.grayscale(image))
        try:
            regions = extract_ocr_regions(image)
        except Exception as exc:
            raise IngestionError("PDF OCR failed") from exc

        if not regions:
            # Fall back to a single empty-ish page unit so caller can report no text.
            return [ParsedUnit(text="", page=page_index, ocr_confidence=0.0)]
        return [
            ParsedUnit(
                text=region.text,
                page=page_index,
                bbox=region.bbox,
                ocr_confidence=region.confidence,
            )
            for region in regions
        ]

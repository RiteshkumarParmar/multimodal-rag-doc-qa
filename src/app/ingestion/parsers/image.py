"""Image OCR parsing with per-region bounding boxes and confidence.

Uses pytesseract word/line data to produce region-level units. Applies light
preprocessing to improve OCR on screenshots/scans. An optional vision describer
can be injected for low-confidence fallback (disabled by default).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import IngestionError
from app.core.schemas import FileType
from app.ingestion.parsers.base import ParsedUnit


@dataclass
class OCRRegion:
    text: str
    bbox: list[float]
    confidence: float | None


def _to_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number


def _preprocess(image):  # type: ignore[no-untyped-def]
    """Light preprocessing: grayscale + autocontrast. No heavy deps."""
    from PIL import ImageOps

    gray = ImageOps.grayscale(image)
    return ImageOps.autocontrast(gray)


def extract_ocr_regions(image) -> list[OCRRegion]:  # type: ignore[no-untyped-def]
    """Return line-level OCR regions with bboxes/confidence."""
    import pytesseract

    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    grouped: dict[tuple[int, int, int], dict[str, object]] = {}
    n = len(data.get("text", []))
    for i in range(n):
        word = str(data["text"][i]).strip()
        if not word:
            continue
        conf = _to_float(data.get("conf", [None] * n)[i])
        if conf is not None and conf < 0:
            conf = None
        else:
            conf = (conf / 100.0) if conf is not None else None
        key = (
            int(data.get("block_num", [0] * n)[i]),
            int(data.get("par_num", [0] * n)[i]),
            int(data.get("line_num", [0] * n)[i]),
        )
        left = float(data.get("left", [0] * n)[i])
        top = float(data.get("top", [0] * n)[i])
        width = float(data.get("width", [0] * n)[i])
        height = float(data.get("height", [0] * n)[i])
        entry = grouped.setdefault(
            key,
            {
                "words": [],
                "confs": [],
                "x1": left,
                "y1": top,
                "x2": left + width,
                "y2": top + height,
            },
        )
        entry["words"].append(word)  # type: ignore[attr-defined]
        if conf is not None:
            entry["confs"].append(conf)  # type: ignore[attr-defined]
        entry["x1"] = min(float(entry["x1"]), left)
        entry["y1"] = min(float(entry["y1"]), top)
        entry["x2"] = max(float(entry["x2"]), left + width)
        entry["y2"] = max(float(entry["y2"]), top + height)

    regions: list[OCRRegion] = []
    for key in sorted(grouped):
        entry = grouped[key]
        words = list(entry["words"])  # type: ignore[arg-type]
        confs = list(entry["confs"])  # type: ignore[arg-type]
        text = " ".join(words).strip()
        if not text:
            continue
        regions.append(
            OCRRegion(
                text=text,
                bbox=[
                    float(entry["x1"]),
                    float(entry["y1"]),
                    float(entry["x2"]),
                    float(entry["y2"]),
                ],
                confidence=(sum(confs) / len(confs)) if confs else None,
            )
        )
    return regions


class ImageParser:
    file_type = FileType.IMAGE

    def __init__(
        self,
        *,
        vision_describer: Callable[[Path], str] | None = None,
        vision_fallback_enabled: bool = False,
        low_confidence_threshold: float = 0.6,
    ) -> None:
        self._vision_describer = vision_describer
        self._vision_fallback_enabled = vision_fallback_enabled
        self._low_confidence_threshold = low_confidence_threshold

    def parse(self, path: Path, *, file_name: str) -> list[ParsedUnit]:
        try:
            from PIL import Image
        except ImportError as exc:
            raise IngestionError("OCR dependencies are not installed") from exc

        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                width, height = image.size
                preprocessed = _preprocess(image)
        except Exception as exc:
            raise IngestionError("could not open image") from exc

        try:
            regions = extract_ocr_regions(preprocessed)
        except Exception as exc:
            raise IngestionError("could not OCR image") from exc

        units: list[ParsedUnit] = []
        for region in regions:
            units.append(
                ParsedUnit(
                    text=region.text,
                    bbox=region.bbox,
                    ocr_confidence=region.confidence,
                )
            )

        avg_conf = None
        confs = [u.ocr_confidence for u in units if u.ocr_confidence is not None]
        if confs:
            avg_conf = sum(confs) / len(confs)

        # Optional vision fallback when OCR is missing or low-confidence.
        if self._vision_fallback_enabled and self._vision_describer is not None:
            should_fallback = not units or (
                avg_conf is not None and avg_conf < self._low_confidence_threshold
            )
            if should_fallback:
                try:
                    description = self._vision_describer(path).strip()
                except Exception:
                    description = ""
                if description:
                    units.append(
                        ParsedUnit(
                            text=f"[Vision description] {description}",
                            bbox=[0.0, 0.0, float(width), float(height)],
                            ocr_confidence=None,
                        )
                    )

        if not units:
            # Keep a deterministic failure for blank/unreadable images.
            raise IngestionError("image contains no OCR text")
        return units

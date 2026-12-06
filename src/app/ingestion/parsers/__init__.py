"""Default parser registry. Heavy dependencies are imported lazily by each parser."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.ingestion.parsers.base import ParserRegistry
from app.ingestion.parsers.docx import DOCXParser
from app.ingestion.parsers.image import ImageParser
from app.ingestion.parsers.pdf import PDFParser
from app.ingestion.parsers.video import VideoParser


def default_parser_registry(
    *,
    max_video_seconds: int = 900,
    video_frame_interval_s: int = 60,
    video_frame_mode: str = "interval",
    video_scene_threshold: float = 0.35,
    vision_describer: Callable[[Path], str] | None = None,
    vision_fallback_enabled: bool = False,
    ocr_low_confidence: float = 0.6,
) -> ParserRegistry:
    return ParserRegistry(
        [
            PDFParser(),
            DOCXParser(),
            ImageParser(
                vision_describer=vision_describer,
                vision_fallback_enabled=vision_fallback_enabled,
                low_confidence_threshold=ocr_low_confidence,
            ),
            VideoParser(
                max_seconds=max_video_seconds,
                frame_interval_s=video_frame_interval_s,
                frame_mode=video_frame_mode,
                scene_threshold=video_scene_threshold,
            ),
        ]
    )

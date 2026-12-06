"""Parser interface and shared location-aware unit model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.core.schemas import FileType


@dataclass
class ParsedUnit:
    text: str
    page: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    bbox: list[float] | None = None
    frame_ts: float | None = None
    section_path: list[str] = field(default_factory=list)
    ocr_confidence: float | None = None
    asr_confidence: float | None = None


class Parser(Protocol):
    file_type: FileType

    def parse(self, path: Path, *, file_name: str) -> list[ParsedUnit]: ...


class ParserRegistry:
    def __init__(self, parsers: list[Parser]) -> None:
        self._parsers = {parser.file_type: parser for parser in parsers}

    def for_type(self, file_type: FileType) -> Parser:
        parser = self._parsers.get(file_type)
        if parser is None:
            raise ValueError(f"no parser registered for {file_type.value}")
        return parser


def clean_text(text: str) -> str:
    return " ".join(text.replace("\x00", " ").split())

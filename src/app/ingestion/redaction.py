"""PII redaction before indexing; Presidio is used when available."""

from __future__ import annotations

import logging
import re
from typing import Protocol

from app.core.errors import IngestionError

logger = logging.getLogger(__name__)


class Redactor(Protocol):
    def redact(self, text: str) -> str: ...


_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


class RegexRedactor:
    """Deterministic fallback. It is not a substitute for Presidio in production."""

    def redact(self, text: str) -> str:
        text = _EMAIL.sub("<EMAIL>", text)
        text = _SSN.sub("<SSN>", text)
        text = _CARD.sub("<CARD>", text)
        return _PHONE.sub("<PHONE>", text)


class PresidioRedactor:
    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self._model_name = model_name
        self._engine = None

    def _get_engine(self):  # type: ignore[no-untyped-def]
        if self._engine is None:
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import SpacyNlpEngine

            nlp = SpacyNlpEngine(
                models=[{"lang_code": "en", "model_name": self._model_name}]
            )
            nlp.load()
            self._engine = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
        return self._engine

    def redact(self, text: str) -> str:
        engine = self._get_engine()
        results = engine.analyze(text=text, language="en")
        if not results:
            return text
        # Replace from the end so offsets stay valid.
        redacted = text
        for result in sorted(results, key=lambda item: item.start, reverse=True):
            placeholder = f"<{result.entity_type}>"
            redacted = redacted[: result.start] + placeholder + redacted[result.end :]
        return redacted


def create_redactor(provider: str) -> Redactor:
    provider = provider.lower().strip()
    if provider == "regex":
        logger.warning("PII redaction using regex fallback (development only)")
        return RegexRedactor()
    if provider == "presidio":
        try:
            redactor = PresidioRedactor()
            redactor._get_engine()
            return redactor
        except Exception as exc:
            raise IngestionError("Presidio redaction is unavailable") from exc
    if provider == "auto":
        try:
            redactor = PresidioRedactor()
            redactor._get_engine()
            return redactor
        except Exception as exc:
            logger.warning(
                "Presidio unavailable; using regex redaction fallback",
                extra={"error_type": type(exc).__name__},
            )
            return RegexRedactor()
    raise IngestionError("unknown redaction provider")

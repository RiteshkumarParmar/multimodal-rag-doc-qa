"""Deterministic blocks for risky promises that are absent from the evidence.

The model must never invent guarantees, specific timelines or amounts. This check is
plain code so it does not depend on another model call agreeing with the first one.
"""

from __future__ import annotations

import re

from app.core.schemas import RetrievedChunk

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_RISKY = re.compile(
    r"\b(?:guarantee[sd]?|promise[sd]?|assure[sd]?|risk[- ]free|money[- ]back)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:business\s+)?(?:hours?|days?|weeks?|months?|years?)\b"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:hours?|days?|weeks?|months?|years?)\b"
    r"|(?:[$€£]\s?\d[\d,]*(?:\.\d+)?)"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:usd|eur|gbp|dollars?|euros?|credits?)\b",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def find_unsupported_risky_claims(answer: str, evidence: list[RetrievedChunk]) -> list[str]:
    """Return sentences containing a risky token whose exact text is absent from evidence."""

    evidence_text = _normalise(
        " ".join(
            part
            for item in evidence
            for part in (item.chunk.text, item.parent_text or "")
            if part
        )
    )
    flagged: list[str] = []
    for sentence in _SENTENCE.split(answer):
        sentence = sentence.strip()
        if not sentence:
            continue
        for match in _RISKY.finditer(sentence):
            token = _normalise(match.group(0))
            if token not in evidence_text:
                flagged.append(sentence[:240])
                break
    return list(dict.fromkeys(flagged))

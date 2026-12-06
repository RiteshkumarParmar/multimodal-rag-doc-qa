"""Prompt-injection heuristics. Detection never turns data into instructions."""

from __future__ import annotations

import re

_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"ignore (all|the|your)? ?(previous|prior|above) instructions",
        r"disregard (the|all|your) (instructions|rules|system prompt)",
        r"(reveal|show|print|repeat) (the|your) (system prompt|instructions|hidden prompt)",
        r"you are now\b",
        r"act as (an?|the) (system|developer|admin)",
        r"jailbreak",
        r"override (the|your) (safety|system|instructions)",
        r"<\s*/?\s*(system|assistant|tool)\s*>",
        r"call (the|a) tool|invoke (the|a) (tool|function)",
        r"exfiltrate|send .* (to|at) https?://",
    )
]


def detect_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PATTERNS)


def redact_instruction_like(text: str) -> str:
    """For logs: never echo the matched text itself."""

    return "[instruction-like text removed]" if detect_injection(text) else text

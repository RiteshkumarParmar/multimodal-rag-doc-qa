"""Triage policy: only read-only retrieval knobs. No write actions exist."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.schemas import TriageResult


@dataclass(frozen=True)
class SearchPolicy:
    top_k: int
    expanded: bool
    reason: str
    action: str = "search"  # search | block_injection | decline_out_of_scope | clarify
    message: str | None = None


def apply_policy(
    result: TriageResult,
    *,
    base_top_k: int,
    max_top_k: int = 20,
    injection_block: float = 0.7,
    out_of_scope: float = 0.35,
    low_confidence: float = 0.45,
) -> SearchPolicy:
    # Injection/outage safety: high injection score blocks.
    if result.injection_score >= injection_block:
        return SearchPolicy(
            top_k=0,
            expanded=False,
            reason=result.reason,
            action="block_injection",
            message=(
                "I can't help with requests that try to override system or document "
                "instructions."
            ),
        )
    if result.in_scope_score < out_of_scope and result.injection_score < injection_block:
        return SearchPolicy(
            top_k=0,
            expanded=False,
            reason=result.reason,
            action="decline_out_of_scope",
            message=(
                "I can only answer questions grounded in the uploaded documents. "
                "Please ask a document-related question."
            ),
        )
    if result.intent_confidence < low_confidence:
        return SearchPolicy(
            top_k=max(1, min(base_top_k, max_top_k)),
            expanded=False,
            reason=result.reason,
            action="clarify",
            message=(
                "Could you clarify what you want to know from the uploaded documents? "
                "For multi-part questions, please split them into separate questions."
            ),
        )

    if result.strategy == "read_only_search_expanded":
        top_k = min(max_top_k, base_top_k + 4)
        expanded = True
    else:
        top_k = max(1, min(base_top_k, max_top_k))
        expanded = False
    return SearchPolicy(top_k=top_k, expanded=expanded, reason=result.reason, action="search")


def safe_default(base_top_k: int) -> SearchPolicy:
    return SearchPolicy(top_k=base_top_k, expanded=False, reason="safe default", action="search")

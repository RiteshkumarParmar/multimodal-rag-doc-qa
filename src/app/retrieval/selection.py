"""Evidence selection: dedupe, parent context, context budget. No model calls."""

from __future__ import annotations

import hashlib
import re

from app.core.schemas import RetrievedChunk

_WHITESPACE = re.compile(r"\s+")


def normalised_text_hash(text: str) -> str:
    normalised = _WHITESPACE.sub(" ", text).strip().lower()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def approximate_tokens(text: str) -> int:
    """Conservative local estimate; the real model tokeniser is not a dependency."""

    return max(1, (len(text) + 3) // 4)


def select_evidence(
    candidates: list[RetrievedChunk],
    *,
    max_context_chars: int,
    top_k: int,
    max_chunks_per_file: int = 4,
    max_context_tokens: int | None = None,
) -> list[RetrievedChunk]:
    """Keep highest-ranked unique chunks within per-file and context budgets."""

    selected: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    per_file: dict[str, int] = {}
    used_chars = 0
    used_tokens = 0
    for candidate in candidates:
        chunk = candidate.chunk
        text = chunk.text
        text_hash = normalised_text_hash(text)
        if chunk.chunk_id in seen_ids or text_hash in seen_hashes:
            continue
        if per_file.get(chunk.file_id, 0) >= max_chunks_per_file:
            continue
        tokens = approximate_tokens(text)
        over_chars = used_chars + len(text) > max_context_chars
        over_tokens = (
            max_context_tokens is not None and used_tokens + tokens > max_context_tokens
        )
        if (over_chars or over_tokens) and selected:
            break
        seen_ids.add(chunk.chunk_id)
        seen_hashes.add(text_hash)
        per_file[chunk.file_id] = per_file.get(chunk.file_id, 0) + 1
        selected.append(candidate)
        used_chars += len(text)
        used_tokens += tokens
        if len(selected) >= top_k:
            break
    return selected


def attach_parent_context(
    evidence: list[RetrievedChunk],
    parents: dict[str, str],
    *,
    max_chars: int,
) -> list[RetrievedChunk]:
    attached: list[RetrievedChunk] = []
    for item in evidence:
        parent_id = item.chunk.parent_id
        if parent_id and parent_id in parents:
            parent_text = parents[parent_id][:max_chars]
            attached.append(item.model_copy(update={"parent_text": parent_text}))
        else:
            attached.append(item)
    return attached

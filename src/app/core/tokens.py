"""Token generation and hashing for opaque server-issued sessions."""

from __future__ import annotations

import hashlib
import secrets
import uuid

from app.core.schemas import WORKSPACE_ID_RE


def new_workspace_id() -> str:
    value = uuid.uuid4().hex
    if not WORKSPACE_ID_RE.fullmatch(value):  # pragma: no cover - defensive
        raise RuntimeError("generated workspace id is invalid")
    return value


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()

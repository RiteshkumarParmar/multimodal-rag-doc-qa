"""Replaceable session-authentication boundary.

The rest of the app depends on this interface, never on a specific token format. A JWT
or external identity provider can replace the opaque-token implementation later without
touching route code or allowing request-supplied workspace IDs.
"""

from __future__ import annotations

from typing import Protocol

from app.core.schemas import SessionRecord
from app.core.tokens import hash_token
from app.db.repository import Repository


class SessionAuthenticator(Protocol):
    async def authenticate(self, token: str) -> SessionRecord | None: ...


class OpaqueTokenAuthenticator:
    def __init__(self, repository: Repository) -> None:
        self._repository = repository

    async def authenticate(self, token: str) -> SessionRecord | None:
        if not token.strip():
            return None
        return await self._repository.get_session_by_token_hash(hash_token(token))

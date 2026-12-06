"""API dependencies: server-issued session -> trusted workspace scope."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, Request

from app.container import Container
from app.core.errors import AuthError
from app.core.schemas import SessionRecord, WorkspaceScope
from app.core.scope import scope_from_session


def get_container(request: Request) -> Container:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise AuthError("application is not initialized")
    return container


def _bearer_token(authorization: str | None) -> str:
    if not authorization:
        raise AuthError("missing session token")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthError("invalid authorization header")
    return token.strip()


async def get_session(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> SessionRecord:
    token = _bearer_token(authorization)
    container = get_container(request)
    session = await container.authenticator.authenticate(token)
    if session is None:
        raise AuthError("invalid or expired session")
    return session


async def get_scope(
    session: Annotated[SessionRecord, Depends(get_session)],
) -> WorkspaceScope:
    return scope_from_session(session)


ContainerDep = Annotated[Container, Depends(get_container)]
ScopeDep = Annotated[WorkspaceScope, Depends(get_scope)]

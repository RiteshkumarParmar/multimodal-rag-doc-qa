"""Qdrant payload filters. Scope and validity are enforced in every prefetch and fusion."""

from __future__ import annotations

from qdrant_client import models as qm

from app.core.errors import ScopeError
from app.core.schemas import DocumentStatus, WorkspaceScope


def build_scope_filter(
    scope: WorkspaceScope | str,
    *,
    status: DocumentStatus | str = DocumentStatus.PUBLISHED,
    file_ids: list[str] | None = None,
) -> qm.Filter:
    """Build the mandatory filter: workspace scope AND published status.

    Raises ScopeError (fail closed) rather than returning an unscoped filter. Only
    published documents are retrievable, so any other status is rejected here too.
    """

    if isinstance(scope, str):
        try:
            scope = WorkspaceScope(workspace_id=scope)
        except ValueError as exc:
            raise ScopeError("cannot build retrieval filter without a validated scope") from exc
    if not isinstance(scope, WorkspaceScope) or not scope.workspace_id:
        raise ScopeError("cannot build retrieval filter without a validated scope")
    try:
        requested_status = DocumentStatus(status)
    except ValueError as exc:
        raise ScopeError("unknown document status") from exc
    if requested_status is not DocumentStatus.PUBLISHED:
        raise ScopeError("only published documents may be retrieved")

    must: list[qm.Condition] = [
        qm.FieldCondition(
            key="workspace_id",
            match=qm.MatchValue(value=scope.workspace_id),
        ),
        qm.FieldCondition(
            key="status",
            match=qm.MatchValue(value=requested_status.value),
        ),
    ]
    if file_ids:
        must.append(
            qm.FieldCondition(key="file_id", match=qm.MatchAny(any=list(dict.fromkeys(file_ids))))
        )
    return qm.Filter(must=must)


def _has_match(condition: qm.Condition, key: str, value: str) -> bool:
    if not isinstance(condition, qm.FieldCondition) or condition.key != key:
        return False
    match = condition.match
    return isinstance(match, qm.MatchValue) and match.value == value


def require_filter(flt: qm.Filter | None) -> qm.Filter:
    """Guard used at the storage boundary. Rejects any filter that is not fully scoped."""

    if flt is None or not flt.must:
        raise ScopeError("refusing unscoped retrieval")
    published_only = any(
        _has_match(condition, "status", DocumentStatus.PUBLISHED.value)
        for condition in flt.must
    )
    if not published_only:
        raise ScopeError("refusing retrieval without published status")
    workspace_scoped = any(
        isinstance(condition, qm.FieldCondition)
        and condition.key == "workspace_id"
        and isinstance(condition.match, qm.MatchValue)
        and bool(condition.match.value)
        for condition in flt.must
    )
    if not workspace_scoped:
        raise ScopeError("refusing retrieval without workspace scope")
    return flt

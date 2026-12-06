"""Application errors mapped to explicit HTTP responses. Never fabricate success."""

from __future__ import annotations


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code


class ScopeError(AppError):
    status_code = 403
    code = "scope_unavailable"


class AuthError(AppError):
    status_code = 401
    code = "unauthorized"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationError(AppError):
    status_code = 422
    code = "invalid_input"


class UploadRejectedError(AppError):
    status_code = 413
    code = "upload_rejected"


class IngestionError(AppError):
    status_code = 422
    code = "ingestion_failed"


class RetrievalError(AppError):
    status_code = 503
    code = "retrieval_failed"


class GenerationError(AppError):
    status_code = 502
    code = "generation_failed"

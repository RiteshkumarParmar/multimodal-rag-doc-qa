"""Logging helpers: allowlisted structured fields; PII is redacted if it ever appears."""

from __future__ import annotations

import logging
import re

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
OTP = re.compile(
    r"(?i)\b(?:otp|one[- ]time(?: password)?|verification code|passcode)[:\s]*\d{4,8}\b"
)

_ALLOWED_EXTRA = {
    "file_id",
    "chunk_id",
    "chunk_ids",
    "file_type",
    "status",
    "score",
    "scores",
    "latency_ms",
    "count",
    "chunk_count",
    "parent_count",
    "candidate_count",
    "query_count",
    "invalid_count",
    "error_type",
    "event",
    "request_id",
    "retrieved_ids",
    "reranked_ids",
    "selected_ids",
    "stage_ms",
    "action",
}


def redact_for_logs(text: str) -> str:
    text = EMAIL.sub("<EMAIL>", text)
    text = SSN.sub("<SSN>", text)
    text = CARD.sub("<CARD>", text)
    text = OTP.sub("<OTP>", text)
    return PHONE.sub("<PHONE>", text)


class SensitiveLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_for_logs(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_for_logs(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_for_logs(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def safe_extra(fields: dict[str, object]) -> dict[str, object]:
    """Drop any field that is not explicitly safe to log."""

    return {key: value for key, value in fields.items() if key in _ALLOWED_EXTRA}


def log_event(logger: logging.Logger, event: str, **fields: object) -> None:
    logger.info(event, extra={"event": event, **safe_extra(fields)})

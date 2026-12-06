from __future__ import annotations

import logging

import pytest

from app.security.redact_logs import SensitiveLogFilter, redact_for_logs
from app.triage.classifier import FallbackClassifier
from app.triage.policy import safe_default


def test_redact_logs_masks_sensitive_values() -> None:
    msg = "otp: 123456 card 4111 1111 1111 1111 phone +1 415-555-1212 email a@b.com"
    redacted = redact_for_logs(msg)
    assert "123456" not in redacted
    assert "4111" not in redacted
    assert "415-555-1212" not in redacted
    assert "a@b.com" not in redacted
    assert "<OTP>" in redacted
    assert "<CARD>" in redacted
    assert "<PHONE>" in redacted
    assert "<EMAIL>" in redacted


def test_sensitive_log_filter_redacts_message_and_args() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="user otp: 654321",
        args=("card 4111111111111111",),
        exc_info=None,
    )
    filt = SensitiveLogFilter()
    assert filt.filter(record) is True
    assert "654321" not in record.msg
    assert "4111111111111111" not in str(record.args)


class _BoomClassifier:
    async def classify(self, question: str):  # type: ignore[no-untyped-def]
        raise TimeoutError("timeout")


@pytest.mark.asyncio
async def test_triage_outage_falls_back_to_safe_read_only_search() -> None:
    classifier = FallbackClassifier(_BoomClassifier())
    result = await classifier.classify("What is the warranty period?")
    assert result.reason == "triage-outage-fallback"
    assert result.strategy == "read_only_search"
    policy = safe_default(8)
    assert policy.action == "search"
    assert policy.top_k == 8

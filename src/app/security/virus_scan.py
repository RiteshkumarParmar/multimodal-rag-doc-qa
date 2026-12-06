"""Optional virus-scan hook interface (disabled by default)."""

from __future__ import annotations

from typing import Protocol


class VirusScanner(Protocol):
    def scan(self, *, filename: str, data: bytes) -> None:
        """Raise ValueError/RuntimeError if content is unsafe."""


class NoopVirusScanner:
    def scan(self, *, filename: str, data: bytes) -> None:
        return None


class DisabledVirusScanner(NoopVirusScanner):
    pass

"""Unit tests: citation existence is plain set lookup."""

from __future__ import annotations

from app.generation.citation_validator import validate_citations


def test_valid_citations() -> None:
    result = validate_citations(["a" * 40, "b" * 40], {"a" * 40, "b" * 40})
    assert result.ok
    assert result.valid_ids == ["a" * 40, "b" * 40]
    assert result.invalid_ids == []


def test_invalid_citation_is_rejected() -> None:
    result = validate_citations(["made-up"], {"a" * 40})
    assert not result.ok
    assert result.invalid_ids == ["made-up"]


def test_missing_citation_is_not_ok() -> None:
    result = validate_citations([], {"a" * 40})
    assert not result.ok
    assert result.valid_ids == []


def test_duplicates_are_collapsed() -> None:
    result = validate_citations(["a" * 40, "a" * 40], {"a" * 40})
    assert result.valid_ids == ["a" * 40]

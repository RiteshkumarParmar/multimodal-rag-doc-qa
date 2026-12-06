"""Unit tests: environment aliases and evaluation metric definitions."""

from __future__ import annotations

from app.config import Settings
from evals.metrics import exact_match, ndcg_at_k, recall_at_k, reciprocal_rank, token_f1


def test_openai_key_reads_standard_environment_name(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-value")
    monkeypatch.delenv("DOCQA_OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.openai_api_key == "sk-test-value"


def test_docqa_prefixed_key_wins(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("OPENAI_API_KEY", "standard")
    monkeypatch.setenv("DOCQA_OPENAI_API_KEY", "prefixed")
    settings = Settings(_env_file=None)
    assert settings.openai_api_key == "prefixed"


def test_recall_and_rank_metrics() -> None:
    assert recall_at_k(["a", "b"], {"b"}, 2) == 1.0
    assert recall_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"b"}) == 0.0
    assert ndcg_at_k(["a", "b"], {"b"}, 2) > 0.0


def test_answer_metrics() -> None:
    assert token_f1("two years", "two years") == 1.0
    assert token_f1("two", "two years") < 1.0
    assert exact_match("The Warranty is two years.", "the warranty is two years") == 1.0

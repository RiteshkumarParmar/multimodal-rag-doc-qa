"""Unit tests: hand-computed recall, precision, MRR, nDCG and percentiles."""

from __future__ import annotations

import math

import pytest

from evals.metrics import (
    mean,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_hand_computed() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"b", "c"}
    assert recall_at_k(retrieved, relevant, 1) == 0.0
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert recall_at_k(retrieved, set(), 3) == 0.0


def test_precision_at_k_divides_by_k() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"b", "c"}
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert precision_at_k(retrieved, relevant, 4) == 0.5
    assert precision_at_k(retrieved, relevant, 8) == 0.25
    assert precision_at_k(retrieved, relevant, 0) == 0.0
    assert precision_at_k(retrieved, {"a": 2, "b": 0}, 1) == 1.0


def test_mrr_hand_computed() -> None:
    assert mrr(["a", "b", "c"], {"b"}) == 0.5
    assert mrr(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert mrr(["a"], {"b"}) == 0.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5


def test_ndcg_ungraded_hand_computed() -> None:
    expected = 1.0 / math.log2(3)
    assert ndcg_at_k(["a", "b"], {"b"}, 2) == pytest.approx(expected)
    assert ndcg_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert ndcg_at_k(["a"], set(), 1) == 0.0


def test_ndcg_graded_hand_computed() -> None:
    grades = {"a": 2, "c": 1}
    # Ideal order [a, c, b]: 3/1 + 1/log2(3) + 0 = 3.6309297535714575
    ideal = 3.0 + 1.0 / math.log2(3)
    # Retrieved [a, b, c]: 3/1 + 0 + 1/log2(4) = 3.5
    assert ndcg_at_k(["a", "b", "c"], grades, 3) == pytest.approx(3.5 / ideal)
    # Retrieved [c, b, a]: 1/1 + 0 + 3/log2(4) = 2.5
    assert ndcg_at_k(["c", "b", "a"], grades, 3) == pytest.approx(2.5 / ideal)
    # k=1 retrieved [c]: 1/1 divided by ideal first gain 3/1.
    assert ndcg_at_k(["c"], grades, 1) == pytest.approx(1.0 / 3.0)


def test_percentile_linear_interpolation() -> None:
    values = [4, 1, 3, 2]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 2.5
    assert percentile(values, 95) == pytest.approx(3.85)
    assert percentile(values, 100) == 4.0
    assert percentile([], 50) == 0.0
    assert mean(values) == 2.5

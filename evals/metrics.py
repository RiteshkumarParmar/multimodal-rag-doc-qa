"""Retrieval and answer metrics. Retrieved and generated results stay separate."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping


def _grades(relevant: set[str] | Mapping[str, int]) -> dict[str, int]:
    """Normalise ungraded sets and graded maps to positive integer grades."""

    if isinstance(relevant, Mapping):
        return {
            str(chunk_id): int(grade)
            for chunk_id, grade in relevant.items()
            if int(grade) > 0
        }
    return {str(chunk_id): 1 for chunk_id in relevant}


def recall_at_k(
    retrieved: list[str],
    relevant: set[str] | Mapping[str, int],
    k: int,
) -> float:
    grades = _grades(relevant)
    if not grades or k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & set(grades)) / len(grades)


def precision_at_k(
    retrieved: list[str],
    relevant: set[str] | Mapping[str, int],
    k: int,
) -> float:
    """Fraction of the first k slots that contain a positively graded chunk."""

    if k <= 0:
        return 0.0
    grades = _grades(relevant)
    return len(set(retrieved[:k]) & set(grades)) / k


def reciprocal_rank(
    retrieved: list[str],
    relevant: set[str] | Mapping[str, int],
) -> float:
    grades = _grades(relevant)
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in grades:
            return 1.0 / rank
    return 0.0


def mrr(retrieved: list[str], relevant: set[str] | Mapping[str, int]) -> float:
    return reciprocal_rank(retrieved, relevant)


def ndcg_at_k(
    retrieved: list[str],
    relevant: set[str] | Mapping[str, int],
    k: int,
) -> float:
    """Graded nDCG with exponential gain, ``2**grade - 1``."""

    grades = _grades(relevant)
    if not grades or k <= 0:
        return 0.0
    gains = [grades.get(chunk_id, 0) for chunk_id in retrieved[:k]]
    dcg = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(gains, start=1)
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    ideal = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / ideal if ideal else 0.0


def percentile(values: Iterable[float], p: float) -> float:
    """Linear-interpolated percentile, matching the common numpy definition."""

    items = sorted(float(value) for value in values)
    if not items:
        return 0.0
    if p <= 0:
        return items[0]
    if p >= 100:
        return items[-1]
    position = (len(items) - 1) * p / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return items[lower]
    weight = position - lower
    return items[lower] * (1.0 - weight) + items[upper] * weight


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


_TOKEN = re.compile(r"[a-z0-9]+")


def _answer_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    predicted = _answer_tokens(prediction)
    expected = _answer_tokens(reference)
    if not predicted or not expected:
        return float(predicted == expected)
    common: dict[str, int] = {}
    for token in predicted:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in expected:
        if common.get(token, 0) > 0:
            common[token] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    return float(" ".join(_answer_tokens(prediction)) == " ".join(_answer_tokens(reference)))

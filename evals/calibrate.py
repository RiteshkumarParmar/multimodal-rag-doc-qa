"""Calibration helper for the evidence-score abstention gate.

This script reports top-1 retrieval score distributions for answerable vs
unanswerable questions and prints a threshold grid. It does **not** pick a
production threshold automatically; use the printed grid together with real-model
runs before changing ``DOCQA_MIN_EVIDENCE_SCORE``.

Two modes:
- default: run retrieval on the labelled dataset and use the top-1 hybrid score.
- ``--scores``: read precomputed JSONL rows (``{"score": ..., "answerable": ...}``).

The fake backend is for plumbing only. Real threshold selection requires real
embedding/reranker scores because score scales differ.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from evals.harness import build_backend, build_index, load_cases
from evals.metrics import percentile
from evals.synthetic_corpus import DATASET_VERSION, content_digest


def load_score_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"no score rows in {path}")
    return rows


def summarize_scores(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        "p10": percentile(values, 10),
        "p25": percentile(values, 25),
        "p50": percentile(values, 50),
        "p75": percentile(values, 75),
        "p90": percentile(values, 90),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def threshold_grid(rows: list[dict], steps: int) -> list[dict]:
    scores = [float(row["score"]) for row in rows]
    low = min(scores)
    high = max(scores)
    if high == low:
        high = low + 1.0
    evaluated: list[dict] = []
    for step in range(steps + 1):
        threshold = low + (high - low) * step / steps
        # Predict "answerable" when top-1 score >= threshold.
        predicted_answerable = [row for row in rows if float(row["score"]) >= threshold]
        predicted_unanswerable = [row for row in rows if float(row["score"]) < threshold]
        tp = sum(1 for row in predicted_answerable if row["answerable"])
        fp = sum(1 for row in predicted_answerable if not row["answerable"])
        fn = sum(1 for row in predicted_unanswerable if row["answerable"])
        tn = sum(1 for row in predicted_unanswerable if not row["answerable"])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        answerable_abstention = fn / (tp + fn) if (tp + fn) else 0.0
        unanswerable_abstention = tn / (tn + fp) if (tn + fp) else 0.0
        evaluated.append(
            {
                "threshold": threshold,
                "tp_answerable": tp,
                "fp_unanswerable_passed": fp,
                "fn_answerable_abstained": fn,
                "tn_unanswerable_abstained": tn,
                "precision_answerable": precision,
                "recall_answerable": recall,
                "f1_answerable": f1,
                "false_abstention_rate_on_answerable": answerable_abstention,
                "abstention_rate_on_unanswerable": unanswerable_abstention,
            }
        )
    return evaluated


async def collect_rows(dataset: Path, *, backend: str, top_k: int) -> tuple[list[dict], str]:
    cases = load_cases(dataset)
    embedder, sparse, _reranker, backend_label = build_backend(backend)
    index = await build_index(embedder, sparse)
    try:
        rows: list[dict] = []
        for case in cases:
            dense = await embedder.embed_query(case.question)
            sparse_query = await sparse.encode_query(case.question)
            hits = await index.child_store.hybrid_search(
                index.scope,
                dense_query=dense,
                sparse_query=sparse_query,
                limit=top_k,
                prefetch_limit=max(20, top_k),
            )
            top1 = float(hits[0][1]) if hits else 0.0
            rows.append(
                {
                    "case_id": case.case_id,
                    "question": case.question,
                    "answerable": case.answerable,
                    "category": case.category,
                    "file_type": case.file_type,
                    "score": top1,
                }
            )
        return rows, backend_label
    finally:
        await index.close()


def evaluate(
    dataset: Path | None,
    *,
    scores: Path | None,
    backend: str,
    top_k: int,
    steps: int,
) -> dict:
    if scores is not None:
        rows = load_score_rows(scores)
        # Normalise rows.
        normalised = []
        for row in rows:
            normalised.append(
                {
                    "case_id": row.get("case_id", row.get("question_id", "")),
                    "score": float(row["score"]),
                    "answerable": bool(row["answerable"]),
                    "category": row.get("category", ""),
                    "file_type": row.get("file_type", ""),
                }
            )
        rows = normalised
        source = {"scores": str(scores)}
        backend_label = "precomputed-scores"
    else:
        if dataset is None:
            raise ValueError("dataset or --scores is required")
        rows, backend_label = asyncio.run(collect_rows(dataset, backend=backend, top_k=top_k))
        source = {
            "dataset": str(dataset),
            "dataset_version": DATASET_VERSION,
            "corpus_digest": content_digest(),
            "backend": backend,
            "backend_label": backend_label,
            "mode": (
                "offline fake backend: plumbing/label check only"
                if backend == "fake"
                else "real-model run"
            ),
            "top_k": top_k,
        }

    answerable_scores = [float(r["score"]) for r in rows if r["answerable"]]
    unanswerable_scores = [float(r["score"]) for r in rows if not r["answerable"]]
    grid = threshold_grid(rows, steps)
    # Identify max-F1 rows for convenience, but do not hide the full grid.
    max_f1 = max((row["f1_answerable"] for row in grid), default=0.0)
    best_rows = [row for row in grid if row["f1_answerable"] == max_f1]
    return {
        "source": source,
        "distributions": {
            "answerable_top1": summarize_scores(answerable_scores),
            "unanswerable_top1": summarize_scores(unanswerable_scores),
        },
        "note": (
            "The grid is diagnostic output. Do not copy a threshold into production "
            "without a real-model run on a representative labelled set; score scales "
            "differ across dense/RRF/reranked backends."
        ),
        "max_f1_observed": {
            "f1": max_f1,
            "thresholds_at_max_f1": [row["threshold"] for row in best_rows],
            "count": len(best_rows),
        },
        "threshold_grid": grid,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/retrieval_synthetic.jsonl"),
    )
    parser.add_argument("--scores", type=Path, default=None)
    parser.add_argument("--backend", choices=["fake", "real"], default="fake")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("evals/results/calibration.json"))
    args = parser.parse_args()

    result = evaluate(
        args.dataset,
        scores=args.scores,
        backend=args.backend,
        top_k=args.top_k,
        steps=args.steps,
    )
    rendered = json.dumps(result, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

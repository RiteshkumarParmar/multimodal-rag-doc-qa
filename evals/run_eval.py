"""Compare retrieval variants on the same labelled queries and write a scorecard.

Default ``--backend fake`` is fully offline. It uses deterministic token-hash
embeddings, a token-hash sparse encoder and a deterministic lexical reranker. It
checks harness plumbing, scoped filters, chunking, fusion and metric code. It is
**not** a semantic retrieval-quality benchmark.

``--backend real`` is opt-in, calls OpenAI embeddings and downloads the BM25 and
cross-encoder models, and reports the real-model numbers.

Metrics are computed only on answerable cases: an unanswerable question has no
relevant chunk, so Recall/Precision/MRR/nDCG are undefined for it. Unanswerable
cases are counted separately and belong to the answer/abstention evaluation.

The parent-child comparison is intentionally evaluated at the parent/context
level on both sides:

* ``parent_child_on``: search child chunks, map hits up to parents.
* ``parent_child_off``: search a flat index whose documents are parent units.

So the difference is the retrieval unit, not an unfair child-vs-parent label.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from evals.harness import (
    VARIANT_DESCRIPTION,
    VARIANT_LEVEL,
    VARIANT_ORDER,
    Case,
    RetrievalHarness,
    build_backend,
    build_index,
    dataset_digest,
    load_cases,
)
from evals.metrics import mean, mrr, ndcg_at_k, percentile, precision_at_k, recall_at_k
from evals.synthetic_corpus import DATASET_VERSION, content_digest

SCORECARD_BEGIN = "<!-- BEGIN GENERATED SCORECARD -->"
SCORECARD_END = "<!-- END GENERATED SCORECARD -->"


@dataclass
class ScoredCase:
    case_id: str
    category: str
    file_type: str
    answerable: bool
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    candidate_recall_at_k: float
    final_precision_at_k: float
    latency_ms: float


def score_case(
    case: Case,
    harness: RetrievalHarness,
    run,
    *,
    top_k: int,
    candidate_k: int,
) -> ScoredCase:
    relevance = harness.relevance_for(case, run.level)
    final_ids = list(run.final_ids)
    candidate_ids = list(run.candidate_ids)
    return ScoredCase(
        case_id=case.case_id,
        category=case.category,
        file_type=case.file_type,
        answerable=case.answerable,
        recall_at_k=recall_at_k(final_ids, relevance, top_k),
        precision_at_k=precision_at_k(final_ids, relevance, top_k),
        mrr=mrr(final_ids, relevance),
        ndcg_at_k=ndcg_at_k(final_ids, relevance, top_k),
        candidate_recall_at_k=recall_at_k(candidate_ids, relevance, candidate_k),
        final_precision_at_k=precision_at_k(final_ids, relevance, top_k),
        latency_ms=run.latency_ms,
    )


def summarize(rows: list[ScoredCase]) -> dict:
    return {
        "cases": len(rows),
        "recall_at_k": mean(row.recall_at_k for row in rows),
        "precision_at_k": mean(row.precision_at_k for row in rows),
        "mrr": mean(row.mrr for row in rows),
        "ndcg_at_k": mean(row.ndcg_at_k for row in rows),
        "candidate_recall_at_k": mean(row.candidate_recall_at_k for row in rows),
        "final_precision_at_k": mean(row.final_precision_at_k for row in rows),
        "latency_ms": {
            "p50": percentile((row.latency_ms for row in rows), 50),
            "p95": percentile((row.latency_ms for row in rows), 95),
        },
    }


def slice_summary(rows: list[ScoredCase], field: str) -> dict[str, dict]:
    grouped: dict[str, list[ScoredCase]] = {}
    for row in rows:
        grouped.setdefault(str(getattr(row, field)), []).append(row)
    return {key: summarize(value) for key, value in sorted(grouped.items())}


def evaluate(
    dataset: Path,
    *,
    backend: str,
    top_k: int,
    candidate_k: int,
) -> dict:
    cases = load_cases(dataset)
    embedder, sparse, reranker, backend_label = build_backend(backend)

    async def run() -> dict:
        index = await build_index(embedder, sparse)
        harness = RetrievalHarness(
            embedder=embedder,
            sparse=sparse,
            index=index,
            reranker=reranker,
            top_k=top_k,
            candidate_k=candidate_k,
        )
        try:
            scored: dict[str, list[ScoredCase]] = {name: [] for name in VARIANT_ORDER}
            for case in cases:
                runs = await harness.run_case(case)
                for name in VARIANT_ORDER:
                    scored[name].append(
                        score_case(
                            case,
                            harness,
                            runs[name],
                            top_k=top_k,
                            candidate_k=candidate_k,
                        )
                    )
            variants: dict[str, dict] = {}
            for name in VARIANT_ORDER:
                rows = [row for row in scored[name] if row.answerable]
                variants[name] = {
                    "level": VARIANT_LEVEL[name],
                    "description": VARIANT_DESCRIPTION[name],
                    "metrics": summarize(rows),
                    "slices": {
                        "category": slice_summary(rows, "category"),
                        "file_type": slice_summary(rows, "file_type"),
                    },
                    "per_case": [
                        asdict(row)
                        for row in scored[name]
                        if row.answerable
                    ],
                }
            answerable = sum(1 for case in cases if case.answerable)
            return {
                "run": {
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                    "dataset": str(dataset),
                    "dataset_digest": dataset_digest(dataset),
                    "dataset_version": DATASET_VERSION,
                    "backend": backend,
                    "backend_label": backend_label,
                    "mode": (
                        "offline fake backend: plumbing/label check only"
                        if backend == "fake"
                        else "real-model run"
                    ),
                    "top_k": top_k,
                    "candidate_k": candidate_k,
                    "corpus_digest": content_digest(),
                    "indexed_children": len(index.children),
                    "indexed_parents": len(index.parents),
                    "scope_workspace": index.scope.workspace_id,
                },
                "dataset_counts": {
                    "cases": len(cases),
                    "answerable": answerable,
                    "unanswerable": len(cases) - answerable,
                },
                "variants": variants,
            }
        finally:
            await index.close()

    return asyncio.run(run())


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _metric_table(result: dict) -> str:
    top_k = result["run"]["top_k"]
    candidate_k = result["run"]["candidate_k"]
    lines = [
        f"| Variant | Level | Recall@{top_k} | Precision@{top_k} | MRR | "
        f"nDCG@{top_k} | Candidate recall@{candidate_k} | p50 ms | p95 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in VARIANT_ORDER:
        variant = result["variants"][name]
        metrics = variant["metrics"]
        lines.append(
            f"| `{name}` | {variant['level']} | {_fmt(metrics['recall_at_k'])} | "
            f"{_fmt(metrics['precision_at_k'])} | {_fmt(metrics['mrr'])} | "
            f"{_fmt(metrics['ndcg_at_k'])} | "
            f"{_fmt(metrics['candidate_recall_at_k'])} | "
            f"{metrics['latency_ms']['p50']:.1f} | "
            f"{metrics['latency_ms']['p95']:.1f} |"
        )
    return "\n".join(lines)


def _slice_table(result: dict, field: str) -> str:
    top_k = result["run"]["top_k"]
    header = (
        f"| Variant | {field.replace('_', ' ').title()} | n | Recall@{top_k} | "
        f"Precision@{top_k} | MRR | nDCG@{top_k} |"
    )
    lines = [
        header,
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in VARIANT_ORDER:
        slices = result["variants"][name]["slices"][field]
        for key, metrics in slices.items():
            lines.append(
                f"| `{name}` | {key} | {metrics['cases']} | "
                f"{_fmt(metrics['recall_at_k'])} | "
                f"{_fmt(metrics['precision_at_k'])} | "
                f"{_fmt(metrics['mrr'])} | {_fmt(metrics['ndcg_at_k'])} |"
            )
    return "\n".join(lines)


def render_scorecard(result: dict) -> str:
    run = result["run"]
    counts = result["dataset_counts"]
    warning = (
        "> **Offline fake backend.** These numbers validate the harness, filters, "
        "chunking and metric definitions. They are not a semantic retrieval-quality "
        "benchmark and must not be used to justify enabling a technique."
        if run["backend"] == "fake"
        else "> **Real-model run.** Numbers were produced by the models named below."
    )
    return "\n\n".join(
        [
            warning,
            (
                f"- Date (UTC): {run['date']}\n"
                f"- Dataset: `{run['dataset']}` (version `{run['dataset_version']}`, "
                f"digest `{run['dataset_digest']}`)\n"
                f"- Backend: {run['backend']} — `{run['backend_label']}`\n"
                f"- Mode: {run['mode']}\n"
                f"- Corpus digest: `{run['corpus_digest']}`; "
                f"indexed children: {run['indexed_children']}, "
                f"parents: {run['indexed_parents']}\n"
                f"- Cases: {counts['cases']} total, {counts['answerable']} answerable, "
                f"{counts['unanswerable']} unanswerable (retrieval metrics use "
                f"answerable cases only)\n"
                f"- Final context depth K: {run['top_k']}; candidate depth: "
                f"{run['candidate_k']}"
            ),
            "### Variant comparison\n\n" + _metric_table(result),
            (
                "Candidate recall is measured on the ranked candidate list before "
                "final context selection. Final precision is measured on the selected "
                "context after dedupe and per-file caps. The two are reported "
                "separately on purpose."
            ),
            "### Slice by category\n\n" + _slice_table(result, "category"),
            "### Slice by file type\n\n" + _slice_table(result, "file_type"),
            (
                "### Variant definitions\n\n"
                + "\n".join(
                    f"- `{name}` ({VARIANT_LEVEL[name]}): {VARIANT_DESCRIPTION[name]}"
                    for name in VARIANT_ORDER
                )
            ),
            (
                "### Interpretation limits\n\n"
                "- The corpus is indexed from the deterministic corpus definition, not "
                "from a generated PDF/DOCX byte round-trip. See "
                "`docs/EVALUATION.md`.\n"
                "- Parent-child is compared at the parent/context level on both sides.\n"
                "- Draft and superseded documents are indexed but excluded by the "
                "mandatory `status=published` filter."
            ),
        ]
    )


def update_scorecard(path: Path, block: str) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Evaluation\n"
    if SCORECARD_BEGIN in existing and SCORECARD_END in existing:
        prefix, rest = existing.split(SCORECARD_BEGIN, 1)
        _, suffix = rest.split(SCORECARD_END, 1)
        updated = (
            prefix
            + SCORECARD_BEGIN
            + "\n\n"
            + block
            + "\n\n"
            + SCORECARD_END
            + suffix
        )
    else:
        updated = (
            existing.rstrip()
            + "\n\n"
            + SCORECARD_BEGIN
            + "\n\n"
            + block
            + "\n\n"
            + SCORECARD_END
            + "\n"
        )
    path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/retrieval_synthetic.jsonl"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--backend", choices=["fake", "real"], default="fake")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/results/retrieval.json"),
    )
    parser.add_argument(
        "--scorecard",
        type=Path,
        default=Path("docs/EVALUATION.md"),
    )
    parser.add_argument("--no-scorecard", action="store_true")
    args = parser.parse_args()

    result = evaluate(
        args.dataset,
        backend=args.backend,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )
    rendered = json.dumps(result, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if not args.no_scorecard:
        update_scorecard(args.scorecard, render_scorecard(result))
        print(f"\nscorecard updated: {args.scorecard}")


if __name__ == "__main__":
    main()

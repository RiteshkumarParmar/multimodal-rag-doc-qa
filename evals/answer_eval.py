"""Answer evaluation on the synthetic labelled dataset.

This is separate from retrieval metrics (``run_eval.py``). It runs the actual
answer-generation plumbing in-process against the deterministic corpus index:

1. retrieve evidence (hybrid, scoped to published docs),
2. select evidence within the configured budgets,
3. generate a structured answer with citation validation.

Default backend is fully offline and uses a deterministic fake "extractive" LLM.
It validates citation/abstention plumbing, not real answer quality.

Reported metrics:
- citation validity / citation-subset rate (returned citations must be a subset
  of retrieved evidence ids),
- abstention rate on unanswerable questions,
- false-abstention rate on answerable questions.

Every run records ``llm_label`` as fake or real.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.core.llm import LangChainStructuredLLM
from app.generation.answer import AnswerGenerator
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.selection import attach_parent_context, select_evidence
from evals.harness import build_backend, build_index, dataset_digest
from evals.offline_backends import FakeAnswerLLM, FakeClaimChecker
from evals.synthetic_corpus import DATASET_VERSION, content_digest


@dataclass
class AnswerCaseResult:
    case_id: str
    answerable: bool
    category: str
    file_type: str
    insufficient_evidence: bool
    abstention_reason: str | None
    citation_ids: list[str]
    evidence_ids: list[str]
    citations_subset_of_evidence: bool
    citation_validity_rate: float
    latency_ms: float
    answer_preview: str


def load_answer_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"dataset is empty: {path}")
    return rows


def evaluate(dataset: Path, *, backend: str, top_k: int) -> dict:
    rows = load_answer_rows(dataset)
    settings = Settings()
    settings.enable_claim_check = True
    settings.enable_risky_claim_block = True

    if backend == "fake":
        embedder, sparse, _reranker, backend_label = build_backend("fake")
        llm = FakeAnswerLLM()
        llm_label = "fake-extractive"
        claim_checker = FakeClaimChecker()
    elif backend == "real":
        embedder, sparse, _reranker, backend_label = build_backend("real", settings)
        if not settings.openai_api_key:
            raise SystemExit("OPENAI_API_KEY is required for --backend real")
        llm = LangChainStructuredLLM(settings.llm_model, settings.openai_api_key)
        llm_label = f"real:{settings.llm_model}"
        claim_checker = FakeClaimChecker() if not settings.enable_claim_check else None
        # For real mode use the real claim checker through AnswerGenerator defaults?
        # Keep it explicit and safe: use LLM claim checker when enabled.
        from app.generation.claim_check import LLMClaimChecker

        claim_checker = LLMClaimChecker(llm) if settings.enable_claim_check else None
    else:
        raise ValueError(f"unknown backend: {backend}")

    async def run() -> dict:
        import time

        index = await build_index(embedder, sparse)
        retriever = HybridRetriever(
            embedder=embedder,
            sparse_encoder=sparse,
            store=index.child_store,
            rewriter=None,
            rrf_k=60,
            prefetch_k=max(20, top_k),
        )
        answerer = AnswerGenerator(llm=llm, claim_checker=claim_checker, settings=settings)
        try:
            results: list[AnswerCaseResult] = []
            for row in rows:
                case_id = str(row["question_id"])
                question = str(row["question"])
                should_abstain = bool(row["should_abstain"])
                started = time.perf_counter()
                outcome = await retriever.retrieve(
                    question, index.scope, top_k=top_k
                )
                evidence = select_evidence(
                    outcome.candidates,
                    max_context_chars=settings.max_context_chars,
                    max_context_tokens=settings.max_context_tokens,
                    max_chunks_per_file=settings.max_chunks_per_file,
                    top_k=top_k,
                )
                parent_ids = [item.chunk.parent_id for item in evidence if item.chunk.parent_id]
                parents = {
                    pid: index.parent_text[pid]
                    for pid in parent_ids
                    if pid in index.parent_text
                }
                evidence = attach_parent_context(evidence, parents, max_chars=2000)
                generated = await answerer.generate(question, evidence)
                latency_ms = (time.perf_counter() - started) * 1000.0

                evidence_ids = [item.chunk.chunk_id for item in evidence]
                citation_ids = [citation.chunk_id for citation in generated.citations]
                subset = all(cid in set(evidence_ids) for cid in citation_ids)
                validity = 1.0 if subset else 0.0
                # For abstained answers there are no citations; count as valid (no bad citation).
                if not citation_ids and generated.insufficient_evidence:
                    validity = 1.0
                    subset = True
                results.append(
                    AnswerCaseResult(
                        case_id=case_id,
                        answerable=not should_abstain,
                        category=str(row.get("category", "")),
                        file_type=str(row.get("file_type", "")),
                        insufficient_evidence=generated.insufficient_evidence,
                        abstention_reason=generated.abstention_reason,
                        citation_ids=citation_ids,
                        evidence_ids=evidence_ids,
                        citations_subset_of_evidence=subset,
                        citation_validity_rate=validity,
                        latency_ms=latency_ms,
                        answer_preview=generated.answer[:160],
                    )
                )

            answerable = [r for r in results if r.answerable]
            unanswerable = [r for r in results if not r.answerable]
            answered = [r for r in results if not r.insufficient_evidence]
            false_abstentions = [r for r in answerable if r.insufficient_evidence]
            correct_abstentions = [r for r in unanswerable if r.insufficient_evidence]
            citation_subset_rate = (
                sum(1 for r in answered if r.citations_subset_of_evidence) / len(answered)
                if answered
                else 1.0
            )
            citation_validity_rate = (
                sum(r.citation_validity_rate for r in results) / len(results)
                if results
                else 1.0
            )
            return {
                "run": {
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                    "dataset": str(dataset),
                    "dataset_digest": dataset_digest(dataset),
                    "dataset_version": DATASET_VERSION,
                    "corpus_digest": content_digest(),
                    "backend": backend,
                    "backend_label": backend_label,
                    "llm_label": llm_label,
                    "mode": (
                        "offline fake backend: plumbing/label check only"
                        if backend == "fake"
                        else "real-model run"
                    ),
                    "top_k": top_k,
                },
                "metrics": {
                    "total_cases": len(results),
                    "answerable_cases": len(answerable),
                    "unanswerable_cases": len(unanswerable),
                    "answered_cases": len(answered),
                    "abstention_rate_on_unanswerable": (
                        len(correct_abstentions) / len(unanswerable) if unanswerable else 0.0
                    ),
                    "false_abstention_rate_on_answerable": (
                        len(false_abstentions) / len(answerable) if answerable else 0.0
                    ),
                    "citation_subset_rate_answered": citation_subset_rate,
                    "citation_validity_rate_all_cases": citation_validity_rate,
                },
                "cases": [asdict(r) for r in results],
            }
        finally:
            await index.close()

    return asyncio.run(run())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/answers_synthetic.jsonl"),
    )
    parser.add_argument("--backend", choices=["fake", "real"], default="fake")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("evals/results/answer_eval.json"))
    args = parser.parse_args()

    result = evaluate(args.dataset, backend=args.backend, top_k=args.top_k)
    rendered = json.dumps(result, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

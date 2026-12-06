"""Retrieval metrics per file type (clean vs noisy) on a small synthetic set.

Uses the deterministic fake backend (plumbing measurement only). The dataset is
synthetic and labelled. Clean/noisy variants simulate OCR/ASR degradation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from app.core.schemas import DocumentStatus, FileType, WorkspaceScope
from app.ingestion.chunking import Chunker
from app.ingestion.parsers.base import ParsedUnit
from app.retrieval.store import QdrantStore
from evals.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from evals.offline_backends import HashingEmbedder, HashingSparse

QUERIES = [
    {
        "question": "What is warranty code WR-2042?",
        "expected_file_types": {"pdf", "image", "video"},
        "variant": "clean",
    },
    {
        "question": "What is warranty code WR-2042?",
        "expected_file_types": {"pdf", "image", "video"},
        "variant": "noisy",
    },
    {
        "question": "What is the invoice total for ZX-9001?",
        "expected_file_types": {"docx"},
        "variant": "clean",
    },
    {
        "question": "What is the invoice total for ZX-9001?",
        "expected_file_types": {"docx"},
        "variant": "noisy",
    },
]


async def run_eval(top_k: int = 3) -> dict:
    scope = WorkspaceScope(workspace_id="eval_workspace")
    embedder = HashingEmbedder(dimension=256)
    sparse = HashingSparse()
    client = AsyncQdrantClient(location=":memory:")
    store = QdrantStore(client=client, collection="eval_filetype", rrf_k=60)
    chunker = Chunker()
    rows = []
    cases = [
        (
            "pdf",
            FileType.PDF,
            "clean",
            "Warranty code WR-2042 expires after twenty four months.",
            {"page": 1},
        ),
        (
            "pdf",
            FileType.PDF,
            "noisy",
            "Warranty code WR 2042 expires after twenty four months",
            {"page": 2},
        ),
        (
            "docx",
            FileType.DOCX,
            "clean",
            "Invoice total is 49 USD for order ZX-9001.",
            {"section_path": ["Invoice"]},
        ),
        (
            "docx",
            FileType.DOCX,
            "noisy",
            "Invoice total is 49 USO for order ZX 900I",
            {"section_path": ["Invoice"]},
        ),
        (
            "image",
            FileType.IMAGE,
            "clean",
            "Warranty code WR-2042 expires after twenty four months.",
            {"bbox": [0.0, 0.0, 100.0, 20.0]},
        ),
        (
            "image",
            FileType.IMAGE,
            "noisy",
            "Warranty code WR 2042 expires after twenty four monthz",
            {"bbox": [0.0, 0.0, 100.0, 20.0]},
        ),
        (
            "video",
            FileType.VIDEO,
            "clean",
            "The demo warranty code is WR 2042 and it lasts twenty four months.",
            {"start_s": 0.0, "end_s": 30.0},
        ),
        (
            "video",
            FileType.VIDEO,
            "noisy",
            "the demo warranty code is w r 2 0 4 2 and it lasts twenty four month",
            {"start_s": 0.0, "end_s": 30.0},
        ),
    ]
    for name, file_type, variant, text, meta in cases:
        unit = ParsedUnit(text=text, **meta)
        bundle = chunker.build(
            units=[unit],
            file_id=f"f_{name}_{variant}",
            file_name=f"{name}_{variant}.bin",
            file_type=file_type,
            workspace_id=scope.workspace_id,
            version=1,
            status=DocumentStatus.PUBLISHED,
        )
        for ch in bundle.children:
            rows.append({"chunk": ch, "variant": variant, "file_type": file_type.value})

    chunks = [r["chunk"] for r in rows]
    dense = await embedder.embed_documents([c.text for c in chunks])
    sparse_vecs = await sparse.encode_documents([c.text for c in chunks])
    await store.ensure_collection(len(dense[0]))
    await store.upsert_chunks(chunks, dense, sparse_vecs)
    meta_by_id = {r["chunk"].chunk_id: r for r in rows}

    results = []
    for q in QUERIES:
        dv = await embedder.embed_query(q["question"])
        sv = await sparse.encode_query(q["question"])
        hits = await store.hybrid_search(
            scope, dense_query=dv, sparse_query=sv, limit=top_k, prefetch_limit=10
        )
        ranked_ids = [chunk.chunk_id for chunk, _score in hits]
        relevant = [
            cid
            for cid, m in meta_by_id.items()
            if m["file_type"] in q["expected_file_types"] and m["variant"] == q["variant"]
        ]
        rel_map = {cid: 1 for cid in relevant}
        results.append(
            {
                "question": q["question"],
                "variant": q["variant"],
                "expected_file_types": sorted(q["expected_file_types"]),
                "recall_at_k": recall_at_k(ranked_ids, relevant, top_k),
                "precision_at_k": precision_at_k(ranked_ids, relevant, top_k),
                "mrr": mrr(ranked_ids, relevant),
                "ndcg_at_k": ndcg_at_k(ranked_ids, rel_map, top_k),
                "retrieved_file_types": [
                    meta_by_id[cid]["file_type"] for cid in ranked_ids if cid in meta_by_id
                ],
            }
        )

    def agg(items: list[dict]) -> dict:
        if not items:
            return {}
        keys = ["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"]
        return {k: sum(i[k] for i in items) / len(items) for k in keys} | {"cases": len(items)}

    by_variant = {v: agg([r for r in results if r["variant"] == v]) for v in ["clean", "noisy"]}
    by_file_type = {
        ft: agg([r for r in results if ft in r["expected_file_types"]])
        for ft in ["pdf", "docx", "image", "video"]
    }
    await client.close()
    return {
        "synthetic": True,
        "backend": "fake:token-hash-dense + token-hash-sparse (plumbing only)",
        "top_k": top_k,
        "by_variant": by_variant,
        "by_file_type": by_file_type,
        "cases": results,
        "notes": [
            "Small synthetic labelled set; measures plumbing/retrieval wiring per file type "
            "and clean/noisy variant.",
            "Not a real OCR/ASR or semantic quality benchmark.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=Path("evals/results/filetype_retrieval_fake.json")
    )
    args = parser.parse_args()
    report = asyncio.run(run_eval(top_k=args.top_k))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

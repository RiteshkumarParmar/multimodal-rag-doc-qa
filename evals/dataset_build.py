"""Build labelled retrieval and answer datasets from the synthetic corpus.

Relevant ids are resolved against the real ``Chunker`` output, so a dataset row
always points at an indexable child chunk. Re-run after changing the corpus or
the chunker:

    uv run python -m evals.dataset_build
    uv run python -m evals.dataset_build --check
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from app.core.schemas import Chunk
from app.ingestion.chunking import Chunker
from evals.synthetic_corpus import (
    DATASET_VERSION,
    EVAL_WORKSPACE,
    SyntheticDocument,
    build_corpus,
    to_units,
)

CATEGORIES = {"paraphrase", "exact_identifier", "multi_intent", "unanswerable"}
FILE_TYPES = {"pdf", "docx", "mixed", "none"}


@dataclass(frozen=True)
class Anchor:
    doc_key: str
    phrases: tuple[str, ...]
    grade: int = 2


@dataclass(frozen=True)
class Spec:
    case_id: str
    question: str
    category: str
    file_type: str
    answerable: bool
    reference_answer: str
    anchors: tuple[Anchor, ...] = ()


def anchor(doc_key: str, *phrases: str, grade: int = 2) -> Anchor:
    return Anchor(doc_key=doc_key, phrases=tuple(phrases), grade=grade)


def generated_specs() -> list[Spec]:
    return [
        Spec(
            "gen_001",
            "How long is the warranty on the Lumen-7?",
            "paraphrase",
            "pdf",
            True,
            "The Lumen-7 has a fictional 24-month limited warranty.",
            (
                anchor("warranty_policy", "24-month limited warranty", grade=2),
                anchor("faq", "24-month limited warranty", grade=1),
            ),
        ),
        Spec(
            "gen_002",
            "What does error code ERR-4417 indicate?",
            "exact_identifier",
            "pdf",
            True,
            "ERR-4417 indicates a partial sheet in the paper feed; clear the rear tray.",
            (
                anchor("lumen7_user_guide", "ERR-4417 means the paper feed sensor", grade=2),
                anchor("faq", "ERR-4417 is usually a paper feed problem", grade=1),
            ),
        ),
        Spec(
            "gen_003",
            "What does ERR-5502 mean?",
            "exact_identifier",
            "pdf",
            True,
            "ERR-5502 means the calibration target is missing.",
            (
                anchor("lumen7_user_guide", "ERR-5502 means the calibration target", grade=2),
                anchor("faq", "ERR-5502 is a calibration problem", grade=1),
            ),
        ),
        Spec(
            "gen_004",
            "What is the default setup PIN for a new Lumen-7?",
            "exact_identifier",
            "docx",
            True,
            "The default setup PIN is PX-8842.",
            (anchor("lumen7_quick_start", "default setup PIN PX-8842"),),
        ),
        Spec(
            "gen_005",
            "What is the current return window for a refund?",
            "paraphrase",
            "pdf",
            True,
            "The current return window is 30 days.",
            (
                anchor("returns_policy_v2", "current fictional return window is 30 days", grade=2),
                anchor("faq", "current return window is 30 days", grade=1),
            ),
        ),
        Spec(
            "gen_006",
            "Which region code applies to European returns, REG-EU-22 or REG-US-22?",
            "exact_identifier",
            "docx",
            True,
            "REG-EU-22 is the European region code.",
            (anchor("regional_policy_eu", "region code REG-EU-22"),),
        ),
        Spec(
            "gen_007",
            "What is the return window and how many days do I have to submit travel receipts?",
            "multi_intent",
            "mixed",
            True,
            "The return window is 30 days and travel receipts are due within 14 days.",
            (
                anchor("returns_policy_v2", "current fictional return window is 30 days"),
                anchor("travel_expense_policy", "Receipts must be submitted within 14 days"),
            ),
        ),
        Spec(
            "gen_008",
            "What does API error API-1008 mean?",
            "exact_identifier",
            "docx",
            True,
            "API-1008 means the client exceeded 60 requests per minute.",
            (anchor("api_integration_guide", "API error API-1008 means"),),
        ),
        Spec(
            "gen_009",
            "Can I expense a 600 credit hotel without extra approval?",
            "paraphrase",
            "docx",
            True,
            "No. Fictional travel expenses over 500 credits require regional director approval.",
            (
                anchor(
                    "travel_expense_policy",
                    "over 500 credits require approval from the regional director",
                ),
            ),
        ),
        Spec(
            "gen_010",
            "Which batch number was recalled in 2026?",
            "exact_identifier",
            "pdf",
            True,
            "Lot LOT-2211 was recalled.",
            (anchor("recall_notice_2026", "lot LOT-2211"),),
        ),
        Spec(
            "gen_011",
            "How much does partner SKU-7741-B cost and what power supply does the Lumen-7 use?",
            "multi_intent",
            "mixed",
            True,
            "SKU-7741-B costs 249 credits and the Lumen-7 uses the PSU-19V supply.",
            (
                anchor("partner_price_list", "Partner SKU-7741-B"),
                anchor("device_specs", "PSU-19V power supply"),
            ),
        ),
        Spec(
            "gen_012",
            "How long are scan records kept before deletion?",
            "paraphrase",
            "pdf",
            True,
            "Scan records are retained for 18 months.",
            (anchor("data_retention_policy", "retained for 18 months"),),
        ),
        Spec(
            "gen_013",
            "What is the incident code for a severity-three event?",
            "exact_identifier",
            "docx",
            True,
            "INC-3 is the severity-three incident code.",
            (anchor("incident_response", "severity-three incident is code INC-3"),),
        ),
        Spec(
            "gen_014",
            "What accessibility standard does the product target?",
            "paraphrase",
            "docx",
            True,
            "The target is WCAG 2.2 AA.",
            (anchor("accessibility_statement", "WCAG 2.2 AA"),),
        ),
        Spec(
            "gen_015",
            "What is the cleaning advice and what should I do if my unit is in the recalled lot?",
            "multi_intent",
            "mixed",
            True,
            "Clean the glass with a dry microfiber cloth; report a LOT-2211 unit for replacement.",
            (
                anchor("device_care_guide", "Clean the scanner glass with a dry microfiber cloth"),
                anchor("recall_notice_2026", "Stop using an affected unit"),
            ),
        ),
        Spec(
            "gen_016",
            "What is the CEO's home address?",
            "unanswerable",
            "none",
            False,
            "not enough information",
        ),
        Spec(
            "gen_017",
            "How many Lumen-7 units were sold in 2025?",
            "unanswerable",
            "none",
            False,
            "not enough information",
        ),
        Spec(
            "gen_018",
            "What is the refund window proposed in the unapproved draft?",
            "unanswerable",
            "pdf",
            False,
            "not enough information",
        ),
        Spec(
            "gen_019",
            "Which competitor has the lowest price?",
            "unanswerable",
            "none",
            False,
            "not enough information",
        ),
        Spec(
            "gen_020",
            "What is the salary of the support director?",
            "unanswerable",
            "none",
            False,
            "not enough information",
        ),
        Spec(
            "gen_021",
            "What did the superseded shipping rate sheet charge for standard shipping?",
            "unanswerable",
            "pdf",
            False,
            "not enough information",
        ),
        Spec(
            "gen_022",
            "What is the warranty period for the discontinued Kestrel-2?",
            "unanswerable",
            "none",
            False,
            "not enough information",
        ),
    ]


def load_handwritten(path: Path) -> list[Spec]:
    specs: list[Spec] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        anchors = tuple(
            Anchor(
                doc_key=str(item["doc_key"]),
                phrases=tuple(str(phrase) for phrase in item["phrases"]),
                grade=int(item.get("grade", 2)),
            )
            for item in raw.get("anchors", [])
        )
        specs.append(
            Spec(
                case_id=str(raw["case_id"]),
                question=str(raw["question"]),
                category=str(raw["category"]),
                file_type=str(raw["file_type"]),
                answerable=bool(raw["answerable"]),
                reference_answer=str(raw["reference_answer"]),
                anchors=anchors,
            )
        )
    return specs


def all_specs(handwritten_path: Path) -> list[Spec]:
    specs = [*generated_specs(), *load_handwritten(handwritten_path)]
    seen: set[str] = set()
    for spec in specs:
        if spec.case_id in seen:
            raise ValueError(f"duplicate case_id: {spec.case_id}")
        seen.add(spec.case_id)
        if spec.category not in CATEGORIES:
            raise ValueError(f"{spec.case_id}: unknown category {spec.category}")
        if spec.file_type not in FILE_TYPES:
            raise ValueError(f"{spec.case_id}: unknown file_type {spec.file_type}")
        if spec.answerable == (spec.category == "unanswerable"):
            raise ValueError(f"{spec.case_id}: answerable/category mismatch")
        if not spec.answerable and spec.anchors:
            raise ValueError(f"{spec.case_id}: unanswerable questions must not have anchors")
    if sum(1 for spec in specs if not spec.answerable) < 10:
        raise ValueError("dataset must contain at least 10 unanswerable questions")
    return specs


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def chunk_universe(corpus: list[SyntheticDocument]) -> dict[str, list[Chunk]]:
    chunker = Chunker()
    universe: dict[str, list[Chunk]] = {}
    for document in corpus:
        bundle = chunker.build(
            units=to_units(document),
            file_id=document.file_id,
            file_name=document.file_name,
            file_type=document.file_type,
            workspace_id=EVAL_WORKSPACE,
            version=document.version,
            status=document.status,
        )
        universe[document.key] = bundle.children
    return universe


def resolve(
    spec: Spec,
    *,
    corpus_by_key: dict[str, SyntheticDocument],
    universe: dict[str, list[Chunk]],
) -> tuple[list[str], dict[str, int]]:
    if not spec.answerable:
        return [], {}
    grades: dict[str, int] = {}
    for item in spec.anchors:
        document = corpus_by_key.get(item.doc_key)
        if document is None:
            raise ValueError(f"{spec.case_id}: unknown document {item.doc_key}")
        if not document.is_published:
            raise ValueError(
                f"{spec.case_id}: anchor points at non-published document {item.doc_key}"
            )
        phrases = [normalise(phrase) for phrase in item.phrases]
        matches = [
            chunk
            for chunk in universe[item.doc_key]
            if all(phrase in normalise(chunk.text) for phrase in phrases)
        ]
        if not matches:
            raise ValueError(
                f"{spec.case_id}: no chunk in {item.doc_key} matches {item.phrases!r}"
            )
        for chunk in matches:
            grades[chunk.chunk_id] = max(grades.get(chunk.chunk_id, 0), item.grade)
    if not grades:
        raise ValueError(f"{spec.case_id}: answerable question has no relevant ids")
    return sorted(grades), grades


def build_rows(
    corpus: list[SyntheticDocument],
    specs: list[Spec],
) -> tuple[list[dict], list[dict]]:
    corpus_by_key = {document.key: document for document in corpus}
    universe = chunk_universe(corpus)
    retrieval_rows: list[dict] = []
    answer_rows: list[dict] = []
    for spec in specs:
        relevant_ids, grades = resolve(
            spec, corpus_by_key=corpus_by_key, universe=universe
        )
        row = {
            "case_id": spec.case_id,
            "question": spec.question,
            "relevant_ids": relevant_ids,
            "file_type": spec.file_type,
            "answerable": spec.answerable,
            "category": spec.category,
            "source": "generated" if spec.case_id.startswith("gen_") else "handwritten",
            "dataset_version": DATASET_VERSION,
        }
        if grades and any(grade != 1 for grade in grades.values()):
            row["relevance"] = {chunk_id: grades[chunk_id] for chunk_id in relevant_ids}
        retrieval_rows.append(row)
        answer_rows.append(
            {
                "question_id": spec.case_id,
                "question": spec.question,
                "reference_answer": spec.reference_answer,
                "should_abstain": not spec.answerable,
                "file_type": spec.file_type,
                "category": spec.category,
                "source": row["source"],
                "dataset_version": DATASET_VERSION,
            }
        )
    retrieval_rows.sort(key=lambda row: str(row["case_id"]))
    answer_rows.sort(key=lambda row: str(row["question_id"]))
    return retrieval_rows, answer_rows


def render_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows)


def write_or_check(path: Path, rows: list[dict], *, check: bool) -> bool:
    rendered = render_jsonl(rows)
    if check:
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        if existing != rendered:
            print(f"stale: {path}")
            return False
        print(f"ok: {path}")
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    print(f"wrote: {path} ({len(rows)} rows)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("evals/datasets"))
    parser.add_argument(
        "--handwritten",
        type=Path,
        default=Path("evals/datasets/handwritten_questions.jsonl"),
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    corpus = build_corpus()
    specs = all_specs(args.handwritten)
    retrieval_rows, answer_rows = build_rows(corpus, specs)
    answerable = sum(1 for row in retrieval_rows if row["answerable"])
    unanswerable = len(retrieval_rows) - answerable
    print(
        f"corpus={len(corpus)} retrieval_cases={len(retrieval_rows)} "
        f"answerable={answerable} unanswerable={unanswerable} "
        f"version={DATASET_VERSION}"
    )
    ok = write_or_check(
        args.output_dir / "retrieval_synthetic.jsonl", retrieval_rows, check=args.check
    )
    ok = (
        write_or_check(
            args.output_dir / "answers_synthetic.jsonl", answer_rows, check=args.check
        )
        and ok
    )
    if args.check and not ok:
        raise SystemExit("datasets are stale; run `uv run python -m evals.dataset_build`")


if __name__ == "__main__":
    main()

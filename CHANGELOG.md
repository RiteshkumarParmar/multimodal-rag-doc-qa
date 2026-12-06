# Changelog

All notable changes are recorded here. Measured results only.

## [0.2.0] - 2026-12-06 (Phase 2 evaluation)

### Added

- Deterministic fictional evaluation corpus (`evals/synthetic_corpus.py`, seed `20261205`, 25 PDF/DOCX docs) with superseded versions, a draft, prompt-injection content, near-duplicates, and exact identifiers/error codes.
- Synthetic PDF/DOCX generator (`scripts/generate_synthetic_data.py`) with manifest/content digest.
- Labelled retrieval and answer datasets (`evals/datasets/retrieval_synthetic.jsonl`, `evals/datasets/answers_synthetic.jsonl`) plus 14 hand-written messy questions (`evals/datasets/handwritten_questions.jsonl`).
- Dataset builder (`evals/dataset_build.py`) that resolves relevance against real `Chunker` child IDs.
- Retrieval metrics: `recall_at_k`, `precision_at_k`, `mrr`, graded `ndcg_at_k`, percentile; hand-computed unit tests.
- Scoped dense/sparse search methods in `QdrantStore` (same mandatory workspace + published-status filter as hybrid).
- Offline evaluation harness (`evals/harness.py`) comparing dense, sparse, hybrid+RRF, hybrid+RRF+lexical-reranker, and parent-child on/off on the same queries.
- Retrieval scorecard writer (`evals/run_eval.py`) with candidate-stage recall vs final-context precision, p50/p95 latency, slices by file type/category, and markdown scorecard in `docs/EVALUATION.md`.
- In-process answer evaluation (`evals/answer_eval.py`) reporting citation subset/validity, abstention on unanswerable, false abstention on answerable, with fake/real LLM label.
- Calibration script (`evals/calibrate.py`) reporting top-1 score distributions and a threshold grid (no hard-coded production threshold).
- Release-gate pytest marker and tests for isolation, citation subset, superseded-not-outranking-current, and structured-output validation.

### Measured (offline fake backend, plumbing only)

- `uv run python -m evals.dataset_build --check`: corpus=25 retrieval_cases=36 answerable=25 unanswerable=11 version=2026-12-05-v1.
- `uv run python -m evals.run_eval --backend fake --top-k 5 --candidate-k 20` (2026-12-05-v1, fake token-hash + lexical reranker): dense Recall@5 0.600 / P@5 0.168 / MRR 0.465 / nDCG@5 0.476; sparse 0.680 / 0.192 / 0.563 / 0.577; hybrid 0.700 / 0.200 / 0.597 / 0.591; hybrid_rerank 0.860 / 0.256 / 0.820 / 0.811; parent_child_on 0.700 / 0.200 / 0.597 / 0.591; parent_child_off 0.700 / 0.200 / 0.597 / 0.591. Candidate recall@20 (hybrid): 0.920. Fake-backend plumbing numbers only.
- `uv run python -m evals.answer_eval --backend fake --top-k 5`: citation subset/validity 1.000; abstention on unanswerable 0.727; false abstention on answerable 0.160 (fake-extractive LLM, plumbing only).
- `uv run python -m evals.calibrate --backend fake --top-k 5`: top-1 distributions reported; grid printed; no production threshold selected.

### Known gaps

- No real-model retrieval/answer benchmark recorded; fake numbers are harness-plumbing only.
- Offline retrieval harness indexes corpus units from `evals/synthetic_corpus.py`, not a PDF/DOCX byte round-trip.
- Query rewriting still off/unmeasured.

## [0.1.0] - 2026-12-05

### Added

- FastAPI service with server-issued sessions and workspace-scoped file/ask endpoints.
- Idempotent multimodal ingestion for PDF, DOCX, image and video with parent/child chunks,
  deterministic IDs, versioning and publish-only-after-success status handling.
- PII redaction interface with Presidio and explicit regex development fallback.
- Qdrant named dense+sparse hybrid retrieval with RRF, mandatory workspace/status filters
  on every prefetch and fusion query, and payload scope defense-in-depth.
- Local CrossEncoder reranker with timeout/error fallback to first-stage order.
- Optional parent context store, evidence selection, triage, optional query rewriting.
- Structured answer generation with citation existence validation, pluggable claim check,
  abstention policy and low-confidence OCR/ASR flags.
- Upload validation with extension, magic-byte and real libmagic MIME checks; DOCX archive
  membership check; injection detection; safe logging helpers; security headers.
- Pending -> processing -> ready/failed file lifecycle, version bump on changed re-upload,
  and `DELETE /files/{file_id}` cleanup of row, original, parents and Qdrant points.
- Structured `SupportAnswer` claims with evidence-subset validation, pluggable claim check,
  deterministic guarantee/timeline/amount blocks, and PDF/DOCX citation labels.
- Evidence dedupe by chunk ID and normalised text, per-file cap, character and approximate
  token budgets.
- Streamlit UI with status/pending icons, deletion and clickable citation source text.
- Docker Compose (Qdrant/API/UI), Dockerfile with OCR/ASR/reranker extras.
- Synthetic data generation, demo seeding, retrieval/answer/OCR-ASR evaluation harnesses.
- 86 tests: unit, integration (local Qdrant) and dedicated `tests/security/` behaviour.
  `ruff` clean.

### Measured

- `uv run pytest`: 86 passed (2026-12-05, local fake models + in-memory Qdrant).
- `uv run ruff check .`: clean (2026-12-05).
- Retrieval harness smoke check (fake hashing backend, 5 synthetic cases): recall@5 1.0,
  MRR 1.0, nDCG@5 1.0. This is a plumbing check, not a quality benchmark. See
  `docs/EVALUATION.md`.

### Known gaps

- Query rewriting and reranker changes are not enabled/justified by a real-model eval gain
  yet; query rewriting stays off.
- In-process task runner is not durable.
- No answer/OCR/ASR real-model benchmark has been recorded.
- Vision-LLM fallback for unreadable scans is not implemented; ingestion fails explicitly.

# doc-qa

Evidence-grounded multimodal document Q&A. Upload PDF, DOCX, image and video files, ask
questions, and receive answers that cite the exact source location (PDF page, DOCX
section, image region, or video timestamp range). When evidence is weak, unvalidated, or
out of scope, the system returns an explicit safe response instead of guessing.

All sample datasets in this repository are synthetic/fictional and labelled as such.

## Quick start

```bash
cp .env.example .env
# set OPENAI_API_KEY in .env (optional for tests/offline evals)

uv sync --extra ml --extra ui --extra eval --extra synthetic
uv run uvicorn app.main:app --reload --app-dir src
```

Run Qdrant (`docker compose up -d qdrant`) or set `DOCQA_QDRANT_PATH=:memory:` for local
development.

## Architecture

```mermaid
flowchart LR
  U[Streamlit UI] -->|HTTP + session token| API[FastAPI]
  API --> TRIAGE[Triage\ncheap/LLM classifier]
  TRIAGE -->|block / decline / clarify| RESP[Safe response]
  TRIAGE -->|read-only search| RET[Hybrid retrieval]
  API --> ING[Ingestion pipeline]
  ING --> PARSE[Parsers\nPDF/DOCX/Image/Video]
  PARSE --> REDACT[Redaction]
  REDACT --> CHUNK[Chunking]
  CHUNK --> EMB[Dense + sparse embeddings]
  EMB --> Q[(Qdrant)]
  EMB --> SQL[(SQLite parents/files)]
  RET --> Q
  RET --> RR[Rerank + selection]
  RR --> GEN[Grounded answer generator]
  GEN --> VAL[Citation/claim/risky-claim validation]
  VAL --> RESP
```

## Demo

```bash
# 1) Start services
docker compose up --build

# 2) Seed synthetic data and index demo docs (local)
make demo

# 3) Open UI
# http://localhost:8501
```

Demo steps:
1. Create a session (UI does this automatically).
2. Upload a synthetic PDF/DOCX/image/video.
3. Ask a question; inspect citation, excerpt, and image bbox/video timestamp preview.
4. Ask an out-of-scope or prompt-injection question; confirm safe decline/block/abstention.

Screenshot placeholders:
- `docs/screenshots/upload.png` (upload + ingestion status)
- `docs/screenshots/answer-citation.png` (answer with citation)
- `docs/screenshots/video-citation.png` (video timestamp citation)

## API

```text
POST /sessions                 -> server-issued session token + workspace id
POST /files                    -> upload (Authorization: Bearer <session token>)
GET  /files                    -> list files in the session's workspace
GET  /files/{file_id}          -> ingestion status
GET  /files/{file_id}/content  -> workspace-scoped original file bytes (image/video preview)
DELETE /files/{file_id}        -> remove row, stored original and all Qdrant points
POST /ask                      -> question, evidence-only answer with citations
GET  /health                   -> component readiness
```

## Phase 4 behavior (triage / query intelligence / hardening)

- **Triage before retrieval** (`src/app/triage`): typed decision with injection score,
  in-scope score, intent + confidence behind a `Classifier` interface. Implementations:
  cheap local sklearn/heuristic classifier (default) and LLM structured-output classifier.
  Policy: block likely injection, decline out-of-scope, clarify/split on low intent
  confidence. Triage outage never bypasses; falls back to plain read-only search.
- **Query intelligence** (config flags): query rewriting (`DOCQA_ENABLE_QUERY_REWRITE`),
  multi-query retrieval with `asyncio.gather` + RRF (`DOCQA_ENABLE_MULTI_QUERY`), and a
  deterministic coverage check for multi-part questions (`DOCQA_ENABLE_COVERAGE_CHECK`).
  The original question is kept for final answer generation.
- **Contextual enrichment** (flag, off by default): adds a short context sentence to
  `context_text` and embeds enriched text; citations/display still use original text.
- **Upload hardening**: size limits, MIME/extension/magic-byte verification, filename
  sanitisation, optional virus-scan hook interface (disabled by default; fail-closed when
  enabled without scanner).
- **Redaction/logging**: PII redaction before indexing (`regex`/`presidio`/`auto`);
  structured logs include request/stage IDs and chunk IDs only (no raw document text,
  OTPs, or card numbers).

## System dependencies (images/video)

- **ffmpeg / ffprobe**: required for video audio extraction/frame sampling. Docker image includes `ffmpeg`.
- **Tesseract OCR** (`tesseract-ocr`): required for image OCR and scanned-PDF OCR fallback. Docker image includes `tesseract-ocr`.
- **faster-whisper** model weights: downloaded on first real ASR run (not used by unit tests).
- Optional vision-LLM description fallback for low-confidence images is behind
  `DOCQA_ENABLE_VISION_FALLBACK=true` (default off).

Unit tests mock OCR/ASR outputs and do not require Tesseract/ffmpeg/model downloads.
Real-model tests are opt-in (`-m real_models`).

## Evaluation

```bash
uv run python -m evals.run_eval --dataset evals/datasets/retrieval_synthetic.jsonl --backend fake
uv run python -m evals.answer_eval --dataset evals/datasets/answers_synthetic.jsonl --backend fake
uv run python -m evals.triage_eval --output evals/results/triage_eval.json
```

`evals/run_eval.py` prints a per-file-type, per-category retrieval scorecard. Offline fake
backends are plumbing-only (labelled) and not semantic quality benchmarks. Real-model runs
are opt-in. See `docs/EVALUATION.md` for measured results only.

## Development

```bash
uv run ruff check .
uv run pytest
uv run pytest -m release_gate
```

Tests never call external APIs. They use deterministic fakes and local Qdrant
(`:memory:`). Real-model runs are opt-in.

## Honest limitations

- No authentication beyond opaque session tokens; no rate limiting/WAF/AV sandboxing.
- Optional virus-scan hook is interface-only and disabled by default.
- Offline evals in this repo are mostly fake-backend plumbing checks; they do not prove
  real OCR/ASR/LLM quality.
- OCR/ASR WER/CER report is based on a small synthetic labelled set; real-model OCR/ASR
  was not executed in this environment.
- Triage cheap classifier is trained on a tiny synthetic set; it is a safety baseline,
  not a production intent model.
- Presidio redaction can remove useful text; regex fallback is less complete.
- In-process task runner is not a durable queue.

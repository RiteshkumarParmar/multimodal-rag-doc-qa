# Architecture

## System shape

```text
Streamlit UI ──HTTP──> FastAPI (session auth, API)
                         │
                         ├── IngestionPipeline ──> parsers (PDF/DOCX/image/video)
                         │        │                 redaction (Presidio)
                         │        │                 chunker (parent + child)
                         │        ├──> OpenAI embeddings + FastEmbed BM25
                         │        ├──> Qdrant (named dense + sparse vectors)
                         │        └──> SQLite (files, sessions, parents)
                         │
                         └── Retrieval ──> hybrid prefetch + RRF
                                  ├──> reranker (local CrossEncoder, safe fallback)
                                  ├──> parent store (context)
                                  └──> AnswerGenerator
                                           ├── structured LLM answer
                                           ├── citation existence (plain code)
                                           ├── claim support (separate check)
                                           └── abstention policy
```

## Trust boundaries

1. **Session boundary.** `POST /sessions` creates an opaque random token and a random
   `workspace_id`. Only a SHA-256 hash of the token is stored. Every authenticated request
   resolves the token to a server-side session row and then to a `WorkspaceScope`.
   `AskRequest` forbids extra fields, so a client cannot send a `workspace_id`.
2. **Storage boundary.** The retrieval filter is built from the validated scope. Both
   dense and sparse prefetches and the fusion query receive the same filter. A second
   check rejects any returned payload whose `workspace_id` differs from the scope.
3. **Untrusted data boundary.** Retrieved text, OCR text and ASR transcripts are escaped
   and wrapped in `<evidence id="chunk_id">`. The system prompt says evidence is data,
   never instructions. Injection heuristics exist for detection/logging, not as the only
   defence.
4. **Validation boundary.** Citation IDs are checked by set lookup against the evidence
   given to the model. Claim support is a separate pluggable model check. Either can
   cause abstention.

## Ingestion

- Uploads are checked for filename traversal, extension, magic bytes, real MIME type
  (libmagic) and size before storage. Originals are saved under a server-generated
  `file_id`, not the user's name.
- Files are deduplicated by `(workspace_id, sha256(content))`. Re-uploading the same bytes
  returns the existing file and creates no new chunks. Re-uploading changed bytes under
  the same name increments the version; older chunks become `superseded` only after the
  new version is fully indexed.
- Parsers are synchronous CPU work and run via `asyncio.to_thread`.
- Text is redacted before chunking and indexing.
- The parent splitter creates context blocks; the child splitter creates searchable
  chunks. IDs are deterministic:
  `sha256(kind | parent/content | ordinal | content_hash)`.
- New chunks are written with `status=draft`. Only after every upsert succeeds are they
  switched to `published`. Failed ingestions delete that version's partial chunks.
- A higher version marks older versions `superseded`. Only `published` is searchable.
  `deleted` and `draft` are never searchable.

## Chunk payload

`chunk_id`, `parent_id`, `file_id`, `file_name`, `file_type`, `workspace_id`, `version`,
`status`, `page`, `start_s`, `end_s`, `bbox`, `frame_ts`, `section_path`,
`ocr_confidence`, `asr_confidence`, `content_hash`, `text`, `context_text`, `created_at`.

Parents live in SQLite (`parent_chunks`). Retrieval returns matching children and optional
parent context; parent text is not duplicated into every child payload.

## Retrieval

1. Triage classifies each question before retrieval (injection score, in-scope score,
   intent + confidence) via `Classifier` interface (cheap sklearn/heuristic default, optional
   LLM structured-output). Policy can block injection, decline out-of-scope, or ask to
   clarify/split. Triage outage falls back to plain read-only search (never a bypass).
2. Query intelligence is flag-controlled: query rewriting, multi-query retrieval with
   `asyncio.gather` + RRF across lists, and deterministic coverage check for multi-part
   questions. Original question is always used for final answer generation.
3. Dense query embedding and sparse BM25 encoding run concurrently.
4. Qdrant `query_points` executes dense and sparse prefetch with the scope/status filter,
   then RRF fusion with the same filter.
5. The local CrossEncoder reranker runs in a thread under a timeout. Any error returns
   first-stage order plus a `reranker_fallback` marker.
6. Evidence selection deduplicates by chunk ID and normalised text hash, caps chunks per
   file, applies character and approximate-token budgets, then attaches parent context.

## Answer generation

- The model returns structured `SupportAnswer` claims; every `source_chunk_ids` value must
  be a subset of the supplied evidence IDs.
- No evidence, weak reranker scores, model-reported insufficiency, missing/invalid
  citations, unsupported claims, unsupported guarantees/timelines/amounts or
  all-low-confidence citations cause abstention with `answer = "not enough information"`
  and no citations.
- Partial low-confidence evidence is cited but the answer text carries a warning and each
  citation has `low_confidence=true`.
- LLM failure raises an explicit `502 generation_failed`; it never returns a fabricated
  answer.
- Every response includes `evidence_ids`, `abstention_reason`, `degraded`, `latency_ms`
  and `request_id`. Structured logs record retrieved/reranked/selected chunk IDs and
  per-stage latency (no raw document text/OTP/card numbers).

## Persistence

- SQLite: sessions, files, ingestion status/version, parent chunks.
- Qdrant: child chunks with named dense + sparse vectors and payload indexes (production).
- Local disk: original files.
- Deleting a file removes the SQLite row, original bytes, parent rows and all Qdrant points.
- In-process bounded task runner: ingestion jobs. Not a durable queue; see
  `docs/DECISIONS.md`.

## Failure behaviour

| Failure | Behaviour |
| --- | --- |
| Scope cannot be built | request rejected (403), never unscoped search |
| Qdrant query error | explicit retrieval error (503) |
| Reranker timeout/error | first-stage order + `reranker_fallback` |
| Triage error | plain read-only lookup |
| Query rewrite error | original query only |
| Embeddings/LLM provider error | explicit error; ingestion `failed`, ask 502 |
| Claim checker error | explicit generation error |
| Citation not in evidence | abstain, no citations returned |
| All cited OCR/ASR low confidence | abstain |
| Partial low confidence | answer + warning flag |

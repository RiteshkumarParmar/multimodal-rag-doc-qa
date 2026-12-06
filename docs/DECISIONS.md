# Decisions

Ambiguities and trade-offs are recorded here. The simplest safe option wins.

## 1. Optional `ml` / `ui` / `eval` / `synthetic` extras

The base install keeps the API and tests lightweight. PyMuPDF, python-docx, Pillow,
Tesseract, faster-whisper, sentence-transformers, Presidio and spaCy are installed with:

```bash
uv sync --extra ml --extra ui --extra eval --extra synthetic
```

(`synthetic` provides PyMuPDF/python-docx for deterministic PDF/DOCX generation; `ml`
also includes them for parsing.) No package is substituted. Parsers and models import
lazily and fail explicitly if the extra is absent. Production Docker installs all extras.

## 2. Redaction provider fallback

`DOCQA_REDACTION_PROVIDER` accepts `presidio`, `regex` or `auto`.

- `presidio`: fail closed if Presidio or `en_core_web_sm` is unavailable.
- `auto` (default development): try Presidio, otherwise log a warning and use a
  deterministic regex fallback.
- `regex`: explicit development fallback.

Production compose sets `presidio`. The regex fallback is not presented as equivalent.

## 3. Local Qdrant limitations (verified against qdrant-client 1.15.1)

- Local mode accepts payload indexes but warns that they have no effect. Tests verify
  filter *semantics*, not index performance. Production must use the server.
- `qdrant_client.models.RrfQuery` / `Rrf` are not present in 1.15.1, so the installed
  client cannot pass a custom RRF `k` to Qdrant. The store uses
  `FusionQuery(fusion=RRF)` (server default). `DOCQA_RRF_K` applies to our own multi-query
  fusion. This gap is covered by a test that verifies both prefetch legs contribute and
  that scope/status filtering applies.
- Named dense + sparse hybrid with prefetch works in local mode and is covered by
  `tests/integration/test_qdrant_hybrid.py`.

## 4. Sessions instead of JWTs

The server generates a random opaque token and stores only its SHA-256 hash with a TTL.
The workspace is a random server-generated ID. This avoids signing-key management and
makes revocation a database operation, but there is no revocation endpoint yet. The
token is sent as `Authorization: Bearer`.

## 5. Internal unscoped file lookup during ingestion

Ingestion receives only a `file_id`, not a client workspace. `get_file_by_id` is used
internally to obtain the stored, trusted `workspace_id`; it is never exposed as an API
parameter. The endpoint then uses that workspace for every write. This keeps workspace
selection out of the request body while avoiding an unverified scope.

## 6. Evidence score thresholds are not comparable across stages

Qdrant RRF scores are small (roughly `1/(k+rank)`); CrossEncoder scores are on a different
scale. `weak_evidence` applies `DOCQA_MIN_EVIDENCE_SCORE` only to reranked candidates.
Raw first-stage results are not thresholded. The default 0.15 is a starting point and must
be calibrated with `evals/calibrate.py` before relying on it.

## 7. Abstention is aggressive by design

Abstain when:

- there is no evidence,
- reranked evidence is below threshold,
- the model reports insufficiency,
- any citation is not in the supplied evidence (invalid IDs are not shown),
- no citation is returned,
- the claim checker rejects support,
- every cited source is low-confidence OCR/ASR.

Partial low confidence is allowed but flagged in the answer and citation. This is stricter
than "answer with a disclaimer" and matches the evidence-grounding requirement.

## 8. Claim-check failure is a generation error

If claim checking is enabled and the checker errors, the request fails with
`502 generation_failed` rather than silently skipping verification. Operators can disable
claim checking explicitly with `DOCQA_ENABLE_CLAIM_CHECK=false`; the response does not hide
that choice because the setting is server-side.

## 9. Query rewriting is off until measured

The implementation exists but is disabled by default. Enabling it requires a measured
retrieval gain on the labelled set, recorded in `docs/EVALUATION.md`. Any rewrite failure
falls back to the original query.

## 10. Triage is read-only and safe-by-default

There are no tool actions in this system. Triage only adjusts retrieval width. Heuristic
classification runs first; the optional LLM classifier falls back to the heuristic on any
error. This satisfies "triage -> plain read-only search".

## 11. In-process task runner

Ingestion jobs run in a bounded `asyncio` task set. This is enough for a single API
container and keeps tests deterministic with `DOCQA_TASKS_INLINE=true`. It is not durable:
restarting the API loses queued jobs and leaves rows in `processing`. A production system
should add a real queue and a stuck-job reaper. This is a known gap, not hidden.

## 12. No vision-LLM fallback yet

The stack allows an optional vision-LLM fallback, but implementing it without a measured
accuracy/cost evaluation would add an unvalidated retrieval path. Scanned PDFs/images use
Tesseract; if OCR finds nothing, ingestion fails explicitly. This is recorded as a gap
rather than silently trusting a model.

## 13. Parent context is not duplicated in child payloads

Children are indexed; parents live in SQLite and are fetched for context after retrieval.
This reduces Qdrant payload size and keeps the parent store replaceable. `context_text` is
reserved in the chunk contract but currently `None`.

## 14. Uploads are buffered for hashing

The API reads an upload up to `max_upload + 1` bytes to enforce size, compute SHA-256 and
verify magic before writing. This is simple and safe under the default 50 MB cap, but it
is memory-bound per concurrent upload. A streaming multipart implementation with a temp
spool is the next step if the cap grows.

## 15. Status lifecycle

`draft` while vectors are being written, `published` only after all upserts and parent
writes succeed, `superseded` for older versions, `deleted` for soft deletion. Search only
matches `published`, so a crash cannot expose partial ingestion.

## 16. No raw validation details in error responses

`RequestValidationError` is mapped to a generic `invalid_input` message so that request
bodies and potentially sensitive values are not echoed. Logs use allowlisted fields.

## 17. Test strategy

Tests use fakes for embeddings, LLM, claim checking, reranking and parsing. No test calls
an external API. Local in-memory Qdrant is used to verify hybrid prefetch/RRF and scoped
filtering. Real-model tests are marked `real_models` and are opt-in.

## 18. Real MIME detection and the Windows package

`ingestion/mime.py` calls libmagic through the `magic` module and rejects any declared
extension whose real MIME type does not match. DOCX is additionally checked as a ZIP
archive containing `[Content_Types].xml` and `word/document.xml`. On Linux/macOS the
`python-magic` package is installed; on Windows `python-magic-bin` supplies the same
`magic` module plus the DLL. This is a packaging substitution, not an API substitution.

## 19. File identity, versions and deletion

A file is identified by `file_id`; content is deduplicated by
`(workspace_id, sha256(content))`. Re-uploading changed bytes under the same sanitised
name bumps the row version, indexes the new version, then marks older Qdrant points
`superseded`. Old chunks are retained but unsearchable; this keeps a failed new ingestion
from destroying the last good version. The stored original is overwritten at the file's
path, so only the current original is retained. `DELETE /files/{file_id}` removes the DB
row, original bytes, parent rows and all Qdrant points. Ingestion re-checks that the row
still exists at the same version before publishing, which makes a delete/upload race fail
closed.

## 20. Context budgets use an approximate token count

No model tokeniser is loaded in the retrieval path. Selection uses a conservative local
estimate of `ceil(chars / 4)` tokens plus a hard character cap. The default
`DOCQA_MAX_CONTEXT_TOKENS=3000` is a bound, not a model-exact measurement. Per-file caps
prevent one long document from crowding out all other files.

## 21. Deterministic risky-promise block

`generation/risky_claims.py` flags guarantees/promises, concrete timelines and monetary
amounts whose exact text is absent from the evidence. This runs in plain code before the
pluggable claim check. It is deliberately conservative and may block a legitimate
paraphrase; the safe failure mode is abstention, not an unsupported promise.

## 22. Phase 2 evaluation harness is offline-first and labelled as plumbing

The Phase 2 evaluation layer runs fully offline by default. The fake backend uses
deterministic token-hash dense/sparse encoders, a lexical reranker, and a simple
extractive fake LLM. Its outputs are labelled (`fake-extractive`, `offline fake backend:
plumbing/label check only`) and are **not** semantic quality benchmarks. Real-model runs
are opt-in (`--backend real`, requires credentials/model downloads).

## 23. Synthetic corpus is the source of truth for offline retrieval eval

`evals/synthetic_corpus.py` is the single deterministic source of truth (seed `20261205`,
25 fictional PDF/DOCX docs) for corpus content and for offline indexing. The harness
indexes corpus units through the real `Chunker` to keep labelled chunk IDs stable; this is
not a PDF/DOCX byte round-trip. PDF/DOCX parsing fidelity is covered separately by parser
smoke/generation checks. Generated files in `data/synthetic/` include a manifest digest.

## 24. Parent-child comparison is at parent/context level

`parent_child_on` retrieves child chunks and maps them to parent/context units.
`parent_child_off` searches a flat parent/context index. Both are evaluated at the same
parent/context level to avoid child-vs-parent label mismatch. The comparison measures the
retrieval unit choice, not a label-definition artifact.

## 25. Calibration reports a grid; it does not select a production threshold

`evals/calibrate.py` prints top-1 score distributions for answerable vs unanswerable cases
and a threshold grid. It intentionally does **not** hard-code or recommend a production
`DOCQA_MIN_EVIDENCE_SCORE`. Score scales differ across dense, RRF, and reranked backends;
apply any threshold only after a real-model run on a representative labelled set.

## 26. Release gates are explicit pytest markers

Minimum release gates are marked `release_gate` and cover cross-workspace isolation,
citation subset/invalid-citation rejection, superseded versions not outranking current
published versions, and structured-output validation. Run with `uv run pytest -m release_gate`.
All tests remain API-free.

## 27. Phase 3 image/video handling is conservative

- Image OCR emits per-region line bboxes/confidence after light preprocessing. Optional
  vision-LLM description fallback is config-gated (`DOCQA_ENABLE_VISION_FALLBACK`, default
  off) and only used for low-confidence/missing OCR; it is never required by tests.
- Scanned PDF pages (no useful text layer) are routed through OCR and emit per-region
  OCR units with page+bbox+confidence.
- Video parsing extracts audio and samples frames (interval default; optional scene mode)
  and runs ASR/frame-OCR concurrently. Near-identical consecutive frames are deduped by
  perceptual hash before OCR. Transcript segments are grouped into time windows.
- Low-confidence cited OCR/ASR sources are flagged; when all cited sources are low
  confidence the answer abstains (never silently trusted).
- OCR/ASR WER/CER eval uses a synthetic labelled media set and jiwer. Where real OCR/ASR
  models were not executed, hypotheses are explicitly labelled simulated clean/noisy
  recognition outputs; real model runs remain opt-in.


## 28. Phase 4 triage is policy-gated and fail-safe

- Triage runs before retrieval and returns typed scores (injection, in-scope, intent
  confidence). `Classifier` interface supports cheap local sklearn/heuristic (default)
  and LLM structured-output modes.
- Policy blocks likely injection, declines out-of-scope, asks to clarify/split on low
  confidence, and otherwise allows read-only search only. No write actions exist.
- Triage outage never bypasses safety controls; it falls back to plain read-only search.

## 29. Query intelligence and enrichment are flag-controlled

- Query rewriting, multi-query retrieval (gather+RRF), coverage check for multi-part
  questions, and contextual enrichment are config flags (default off). Original question
  is preserved for final answer generation.
- Defaults remain off because no real-model A/B gain was measured in this environment;
  offline fake retrieval baseline was measured.

## 30. Hardening trade-offs

- Optional virus-scan hook is an interface only, disabled by default; enabling without a
  configured scanner fails closed.
- Presidio redaction is configurable (`presidio|regex|auto`); redaction can remove useful
  evidence text but reduces PII leakage risk.
- Structured logs include request/stage IDs and chunk IDs; sensitive values are redacted.

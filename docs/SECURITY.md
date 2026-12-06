# Security

## Threat model

Protected assets: documents of other workspaces, original files, retrieved text, PII in
documents, prompt integrity, and the truthfulness of citations.

Primary threats:

- Cross-workspace retrieval through a body parameter, model output or retrieved text.
- Prompt injection in documents/OCR/transcripts causing tool use or answer manipulation.
- Citation fabrication or claiming support that evidence does not provide.
- Malicious uploads (path traversal, wrong content type, oversize/zip bombs).
- Sensitive text leaking into logs or model prompts without redaction.
- Silent trust of low-confidence OCR/ASR.

## Controls and where they live

| Control | Implementation |
| --- | --- |
| Server-issued workspace | `api/sessions.py`, `api/dependencies.py` |
| Replaceable session auth | `core/session_auth.py` (`SessionAuthenticator`) |
| Fail-closed scope | `core/scope.py`, `retrieval/filters.py` |
| Filter on every prefetch and fusion | `retrieval/store.py::hybrid_search` |
| Defense-in-depth payload check | `retrieval/store.py` rejects foreign `workspace_id` |
| Published-only search | `retrieval/filters.py` (metadata filter, not ranking) |
| Untrusted evidence wrapping | `generation/prompts.py` (`escape` + `<evidence>`) |
| Injection detection | `security/injection.py` (heuristics; prompt boundary is primary) |
| Citation existence | `generation/citation_validator.py` (plain set lookup) |
| Claim support | `generation/claim_check.py` (separate pluggable check) |
| Risky promises/timelines/amounts | `generation/risky_claims.py` (deterministic) |
| Abstention | `generation/answer.py`, `generation/abstention.py` |
| Upload validation | `ingestion/validators.py`, `ingestion/mime.py`, `security/upload_limits.py` |
| Version supersession and deletion | `api/files.py`, `ingestion/pipeline.py`, `retrieval/store.py` |
| PII redaction before indexing | `ingestion/redaction.py` |
| No raw-text logging | `security/redact_logs.py`; code logs IDs, counts, scores, latency |
| Session token storage | random token, SHA-256 hash in SQLite, TTL |
| Error responses | generic validation errors; provider errors do not echo source text |

## Prompt injection

- Hidden instructions in PDF text, image OCR, and video transcript are treated as
  untrusted evidence data (prompt boundary + escaping). Tests cover all three paths.
- Triage blocks likely prompt-injection attempts before retrieval (configurable threshold).
  Triage outage never becomes a bypass; it falls back to plain read-only search.

## Deliberate limits

- Sessions are bearer tokens. There is no MFA, token revocation endpoint, IP binding or
  rate limiting. Deploy behind an authenticating gateway for real users.
- The session creation endpoint is unauthenticated by design for the demo. Add admission
  control for a public deployment.
- Uploads are capped at `DOCQA_MAX_UPLOAD_MB` and read into memory for hashing before the
  size check in the streaming path. Keep the cap modest.
- Optional virus-scan hook interface exists (`src/app/security/virus_scan.py`) but is
  disabled by default (`DOCQA_ENABLE_VIRUS_SCAN_HOOK=false`). When enabled without a
  configured scanner the API fails closed. No antivirus engine is bundled.
- DOCX is checked as a ZIP container for the expected `[Content_Types].xml` and
  `word/document.xml` members, but archive-expansion/file sandboxing is still recommended.
- Re-uploading changed bytes under the same name overwrites the stored original at that
  file's path while bumping the indexed version. Only the current original is retained.
- Originals are stored unencrypted on local disk. Use encrypted volumes and backup
  controls in production.
- Presidio is optional at install time (`DOCQA_REDACTION_PROVIDER=presidio|regex|auto`).
  `presidio` fails closed if unavailable; `auto` logs a warning and uses a regex fallback.
  Production compose uses `presidio` and installs `en_core_web_sm`. Trade-off: redaction
  reduces PII leakage risk but can remove useful evidence text.
- Logging filters redact email/phone/SSN/card/OTP-like patterns, but the safest rule is
  enforced by construction: application code never logs chunk text, queries or transcripts.
  Structured ask logs include request_id, chunk IDs, and per-stage latency only.
- Local Qdrant does not enforce payload indexes. Production uses the Qdrant server; the
  workspace/status filter semantics are still verified in local tests.
- The optional vision-LLM fallback mentioned in the stack is not implemented. PDFs with no
  extractable text use Tesseract OCR; scanned images without OCR text fail ingestion
  explicitly.

## Operational checklist

1. Set `DOCQA_REDACTION_PROVIDER=presidio` and install the `ml` extra + spaCy model.
2. Run Qdrant server (not local mode) and create/verify payload indexes on first ingest.
3. Put authentication/rate limiting in front of `/sessions` and upload/ask routes.
4. Use TLS, encrypted storage and least-privilege API keys.
5. Monitor ingestion failures, abstention reasons, reranker fallbacks and Qdrant latency.
6. Do not put raw source text or prompts into logs/traces. LangSmith is off by default.

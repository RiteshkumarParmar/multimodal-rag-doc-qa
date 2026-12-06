# Evaluation

## Rules

- Retrieval metrics and answer metrics are reported **separately**.
- A technique is enabled by default only after a labelled evaluation set shows a measured gain.
  Until then it stays off or is marked "unmeasured" here.
- No benchmark number is written unless it was produced by a command in this repo.
- All included datasets are synthetic/fictional and labelled as such.
- Fake/offline backends are for harness plumbing only. They are never presented as semantic quality benchmarks.

## Datasets

| File | Purpose |
| --- | --- |
| `evals/datasets/retrieval_synthetic.jsonl` | 36 labelled retrieval cases (25 answerable, 11 unanswerable) with real `Chunker` child IDs, categories and file-type slices |
| `evals/datasets/answers_synthetic.jsonl` | 36 answer-eval rows with reference answers and `should_abstain` labels |
| `evals/datasets/handwritten_questions.jsonl` | 14 hand-written messy/informal question specs (source for generated datasets) |
| `evals/datasets/ocr_asr_synthetic.jsonl` | synthetic transcription references/hypotheses (Phase 1 placeholder) |

Dataset notes:

- Dataset version: `2026-12-05-v1`. Corpus seed: `20261205`.
- The corpus contains 25 clearly labelled fictional PDF/DOCX documents (13 PDF, 12 DOCX): superseded returns/shipping versions, a draft returns policy, a prompt-injection bulletin, EU/US near-duplicates, and exact identifiers/error codes.
- Generated cases are spec-driven; handwritten cases include typos and multi-part phrasing and are not derived from the generator.
- Relevant IDs are resolved against real `Chunker` child chunks. If the corpus or chunker changes, regenerate with `uv run python -m evals.dataset_build`.

## Retrieval evaluation

```bash
uv run python -m evals.run_eval \
  --dataset evals/datasets/retrieval_synthetic.jsonl \
  --top-k 5 --candidate-k 20 --backend fake
```

The command compares the same labelled queries across:

- `dense` (dense-only child search)
- `sparse` (sparse-only child search)
- `hybrid` (dense + sparse with RRF)
- `hybrid_rerank` (hybrid + deterministic lexical reranker in fake mode; real cross-encoder in real mode)
- `parent_child_on` (child search mapped to parent/context units)
- `parent_child_off` (flat parent/context index search)

It reports Recall@K, Precision@K, MRR, nDCG@K, p50/p95 latency, slices by `file_type` and `category`, and candidate-stage recall separately from final-context precision. The scorecard is written between the markers below.

Real-model run (opt-in, requires credentials/model downloads):

```bash
OPENAI_API_KEY=... uv run python -m evals.run_eval \
  --dataset evals/datasets/retrieval_synthetic.jsonl \
  --top-k 5 --candidate-k 20 --backend real
```

### Retrieval limitations (honest)

- The offline harness indexes the deterministic corpus definition directly (`evals/synthetic_corpus.py` + `Chunker`), not a generated PDF/DOCX byte round-trip. This keeps labelled IDs stable; it does not measure PDF/DOCX parsing fidelity. Parsing is covered by parser/generation smoke checks.
- `parent_child_on` vs `parent_child_off` is compared at the **parent/context level** on both sides. The difference is the retrieval unit (child-first then map-to-parent vs flat parent index), not a child-vs-parent label mismatch.
- Draft and superseded documents are indexed but excluded by the mandatory `status=published` + workspace scope filter.
- Unanswerable questions are counted in the dataset but excluded from Recall/Precision/MRR/nDCG aggregates (no relevant chunk exists).

## Retrieval scorecard

<!-- BEGIN GENERATED SCORECARD -->

> **Offline fake backend.** These numbers validate the harness, filters, chunking and metric definitions. They are not a semantic retrieval-quality benchmark and must not be used to justify enabling a technique.

- Date (UTC): 2026-12-06T12:37:47+00:00
- Dataset: `evals\datasets\retrieval_synthetic.jsonl` (version `2026-12-05-v1`, digest `a1017a7f11636ca3`)
- Backend: fake — `fake:token-hash-dense + token-hash-sparse + lexical-reranker`
- Mode: offline fake backend: plumbing/label check only
- Corpus digest: `bee1f9d84d4f7e39c980794d3a4ea797b82f10c348620ee95cb126ad827e880b`; indexed children: 97, parents: 97
- Cases: 36 total, 25 answerable, 11 unanswerable (retrieval metrics use answerable cases only)
- Final context depth K: 5; candidate depth: 20

### Variant comparison

| Variant | Level | Recall@5 | Precision@5 | MRR | nDCG@5 | Candidate recall@20 | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | child | 0.600 | 0.168 | 0.465 | 0.476 | 0.920 | 5.9 | 9.8 |
| `sparse` | child | 0.680 | 0.192 | 0.563 | 0.577 | 0.880 | 7.6 | 11.0 |
| `hybrid` | child | 0.700 | 0.200 | 0.597 | 0.591 | 0.920 | 14.1 | 17.3 |
| `hybrid_rerank` | child | 0.860 | 0.256 | 0.820 | 0.811 | 0.920 | 14.9 | 19.4 |
| `parent_child_on` | parent | 0.700 | 0.200 | 0.597 | 0.591 | 0.920 | 13.1 | 17.2 |
| `parent_child_off` | parent | 0.700 | 0.200 | 0.597 | 0.591 | 0.920 | 13.4 | 17.4 |

Candidate recall is measured on the ranked candidate list before final context selection. Final precision is measured on the selected context after dedupe and per-file caps. The two are reported separately on purpose.

### Slice by category

| Variant | Category | n | Recall@5 | Precision@5 | MRR | nDCG@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dense` | exact_identifier | 10 | 0.750 | 0.180 | 0.558 | 0.603 |
| `dense` | multi_intent | 7 | 0.286 | 0.114 | 0.219 | 0.199 |
| `dense` | paraphrase | 8 | 0.688 | 0.200 | 0.562 | 0.560 |
| `sparse` | exact_identifier | 10 | 1.000 | 0.260 | 0.850 | 0.882 |
| `sparse` | multi_intent | 7 | 0.357 | 0.143 | 0.262 | 0.243 |
| `sparse` | paraphrase | 8 | 0.562 | 0.150 | 0.469 | 0.486 |
| `hybrid` | exact_identifier | 10 | 1.000 | 0.260 | 0.850 | 0.882 |
| `hybrid` | multi_intent | 7 | 0.286 | 0.114 | 0.274 | 0.213 |
| `hybrid` | paraphrase | 8 | 0.688 | 0.200 | 0.562 | 0.560 |
| `hybrid_rerank` | exact_identifier | 10 | 1.000 | 0.260 | 0.950 | 0.963 |
| `hybrid_rerank` | multi_intent | 7 | 0.643 | 0.257 | 0.571 | 0.550 |
| `hybrid_rerank` | paraphrase | 8 | 0.875 | 0.250 | 0.875 | 0.850 |
| `parent_child_on` | exact_identifier | 10 | 1.000 | 0.260 | 0.850 | 0.882 |
| `parent_child_on` | multi_intent | 7 | 0.286 | 0.114 | 0.274 | 0.213 |
| `parent_child_on` | paraphrase | 8 | 0.688 | 0.200 | 0.562 | 0.560 |
| `parent_child_off` | exact_identifier | 10 | 1.000 | 0.260 | 0.850 | 0.882 |
| `parent_child_off` | multi_intent | 7 | 0.286 | 0.114 | 0.274 | 0.213 |
| `parent_child_off` | paraphrase | 8 | 0.688 | 0.200 | 0.562 | 0.560 |

### Slice by file type

| Variant | File Type | n | Recall@5 | Precision@5 | MRR | nDCG@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dense` | docx | 9 | 0.667 | 0.133 | 0.537 | 0.570 |
| `dense` | mixed | 4 | 0.375 | 0.150 | 0.333 | 0.289 |
| `dense` | pdf | 12 | 0.625 | 0.200 | 0.454 | 0.468 |
| `sparse` | docx | 9 | 0.778 | 0.156 | 0.472 | 0.550 |
| `sparse` | mixed | 4 | 0.250 | 0.100 | 0.208 | 0.173 |
| `sparse` | pdf | 12 | 0.750 | 0.250 | 0.750 | 0.730 |
| `hybrid` | docx | 9 | 0.667 | 0.133 | 0.556 | 0.585 |
| `hybrid` | mixed | 4 | 0.250 | 0.100 | 0.333 | 0.230 |
| `hybrid` | pdf | 12 | 0.875 | 0.283 | 0.715 | 0.717 |
| `hybrid_rerank` | docx | 9 | 0.778 | 0.156 | 0.722 | 0.737 |
| `hybrid_rerank` | mixed | 4 | 0.625 | 0.250 | 0.500 | 0.520 |
| `hybrid_rerank` | pdf | 12 | 1.000 | 0.333 | 1.000 | 0.964 |
| `parent_child_on` | docx | 9 | 0.667 | 0.133 | 0.556 | 0.585 |
| `parent_child_on` | mixed | 4 | 0.250 | 0.100 | 0.333 | 0.230 |
| `parent_child_on` | pdf | 12 | 0.875 | 0.283 | 0.715 | 0.717 |
| `parent_child_off` | docx | 9 | 0.667 | 0.133 | 0.556 | 0.585 |
| `parent_child_off` | mixed | 4 | 0.250 | 0.100 | 0.333 | 0.230 |
| `parent_child_off` | pdf | 12 | 0.875 | 0.283 | 0.715 | 0.717 |

### Variant definitions

- `dense` (child): dense-only child search
- `sparse` (child): sparse-only child search
- `hybrid` (child): dense + sparse with RRF, child search
- `hybrid_rerank` (child): hybrid RRF candidates re-scored by a deterministic lexical reranker
- `parent_child_on` (parent): hybrid child search mapped up to parent/context units
- `parent_child_off` (parent): hybrid search over a flat parent/context index

### Interpretation limits

- The corpus is indexed from the deterministic corpus definition, not from a generated PDF/DOCX byte round-trip. See `docs/EVALUATION.md`.
- Parent-child is compared at the parent/context level on both sides.
- Draft and superseded documents are indexed but excluded by the mandatory `status=published` filter.

<!-- END GENERATED SCORECARD -->

## Answer evaluation

```bash
uv run python -m evals.answer_eval \
  --dataset evals/datasets/answers_synthetic.jsonl \
  --backend fake --top-k 5
```

Reports (separately from retrieval metrics):

- citation validity / citation-subset-of-evidence rate
- abstention rate on unanswerable questions
- false-abstention rate on answerable questions
- per-case abstention reason and cited/evidence IDs
- `llm_label` (`fake-extractive` or `real:<model>`)

Real-model run (opt-in):

```bash
OPENAI_API_KEY=... uv run python -m evals.answer_eval \
  --dataset evals/datasets/answers_synthetic.jsonl \
  --backend real --top-k 5
```

## Calibration

```bash
uv run python -m evals.calibrate \
  --dataset evals/datasets/retrieval_synthetic.jsonl \
  --backend fake --top-k 5 --steps 20
```

The script prints top-1 score distributions for answerable vs unanswerable questions and a full threshold grid. It does **not** hard-code a production threshold. Apply a threshold only after a real-model run on a representative labelled set; dense/RRF/reranked score scales differ.

## Release gates

Release gates are pytest tests marked `release_gate`. They cover:

- cross-workspace isolation (`tests/security/test_isolation.py`)
- citations are a subset of retrieved evidence / invalid citations rejected (`tests/security/test_citations_and_status.py`, `tests/integration/test_release_gates.py`)
- superseded document versions do not outrank current published versions (`tests/integration/test_versioning.py`)
- structured output validation (`tests/integration/test_release_gates.py`)

Run:

```bash
uv run pytest -m release_gate
```

## OCR/ASR evaluation (Phase 3, synthetic, measured)

Dataset: `evals/datasets/ocr_asr_synthetic.jsonl` (synthetic, clearly labelled). Media was generated with `scripts/generate_synthetic_media.py` (PIL-rendered text images; Windows SAPI TTS audio + ffmpeg video; noisy variant with lower bitrate/degraded encoding). References are known rendered/TTS text; hypotheses are labelled simulated clean/noisy recognition outputs for deterministic WER/CER measurement when real OCR/ASR models are not run.

Command:

```bash
uv sync --extra eval
uv run python -m evals.ocr_asr_eval --output evals/results/ocr_asr_eval.json
```

Measured (2026-12-06, jiwer, synthetic set, 4 rows):

| Modality | Variant | WER | CER |
| --- | --- | ---: | ---: |
| image_ocr | clean | 0.000 | 0.000 |
| image_ocr | noisy | 0.375 | 0.071 |
| video_asr | clean | 0.000 | 0.000 |
| video_asr | noisy | 0.235 | 0.071 |

Aggregate: mean WER 0.153, mean CER 0.036 (synthetic simulated hypotheses; not a real OCR/ASR model benchmark).

## Retrieval per file type (Phase 3, synthetic, fake-backend plumbing)

Command:

```bash
uv run python -m evals.filetype_eval --top-k 3 --output evals/results/filetype_retrieval_fake.json
```

Measured (2026-12-06, fake token-hash dense+sparse, plumbing only; synthetic clean/noisy chunks):

| Variant | Recall@3 | Precision@3 | MRR | nDCG@3 | Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 1.000 | 0.667 | 1.000 | 1.000 | 2 |
| noisy | 1.000 | 0.500 | 0.750 | 0.815 | 2 |

Per expected file type (same small set, mixed clean/noisy cases): pdf 1.000/0.500/0.750/0.815, docx 1.000/0.333/0.750/0.815, image 1.000/0.500/0.750/0.815, video 1.000/0.500/0.750/0.815 (Recall@3/Precision@3/MRR/nDCG@3). Small synthetic plumbing check only; not semantic quality evidence.

## Technique log

| Technique | Default | Eval status | Decision |
| --- | --- | --- | --- |
| Hybrid dense + sparse + RRF | on | fake-backend plumbing measured (2026-12-05-v1); no real quality run | keep, required by stack |
| Local reranker | on | not measured with real cross-encoder on this dataset | required by stack; monitor fallback rate |
| Parent-child context | on | fake-backend plumbing measured at parent level (2026-12-05-v1); no real quality run | structural requirement |
| Query rewriting | off | not measured | keep off until a measured gain |
| Triage/expansion | on (heuristic) | not measured | read-only; safe default on failure |
| Claim check | on | unit-tested behaviour only | keep; fail closed |

Update this table only with measured results, including dataset version, command, and date.


## Phase 4 triage evaluation (synthetic, measured)

Dataset: 20 synthetic labelled messages (`evals/triage_eval.py`, built-in). Labels:
`allow`, `block_injection`, `decline_out_of_scope`, `clarify`.

Command:

```bash
uv run python -m evals.triage_eval --output evals/results/triage_eval.json
```

Measured (local run, 2026-12-06):

| Classifier | Accuracy | p50 latency (ms) | p95 latency (ms) | Est. cost / 1000 questions |
| --- | ---: | ---: | ---: | ---: |
| cheap (sklearn/heuristic, local) | 1.00 (20/20) | 0.594 | 1.012 | $0.00 (no API calls) |
| LLM structured-output | not measured | not measured | not measured | not measured |

Notes: LLM classifier is implemented but was not run in this environment (no API key).
The cheap classifier is trained on a tiny synthetic set and should be treated as a safety
baseline, not a production intent model. Triage outage falls back to plain read-only search
(never a bypass).

## Phase 4 query-intelligence flags (measured/default decision)

Flags (all default off unless noted):
- `DOCQA_ENABLE_QUERY_REWRITE` (default off)
- `DOCQA_ENABLE_MULTI_QUERY` (default off)
- `DOCQA_ENABLE_COVERAGE_CHECK` (default off)
- `DOCQA_ENABLE_CONTEXTUAL_ENRICHMENT` (default off)

Measured evidence:
- Existing fake-backend retrieval scorecard (`evals/results/retrieval_eval_fake.json`)
  was measured with these flags off (baseline). Query rewrite/multi-query require an LLM
  rewriter in this implementation; no real-LLM measurement was run, so defaults remain off.
- Coverage check is deterministic retrieval-only query splitting; no measured gain was
  recorded on the existing synthetic retrieval set, so default remains off.
- Contextual enrichment changes embedding input (original text remains cited/displayed);
  no real-embedding A/B measurement was run in this environment, so default remains off.

Decision: keep all query-intelligence/enrichment flags off by default until a real-model
eval shows improvement.

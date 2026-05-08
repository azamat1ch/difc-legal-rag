# Runbook

Execution, testing, validation, and debugging reference for the repo.

## Required Assets

The public repo defaults to the warm-up phase because only the warm-up gold manifest is checked in. Use `PHASE=final` only with private final-phase assets available locally.

Warm-up assets:

- `data/raw/warmup/questions/questions.json`
- `data/raw/warmup/documents/`

Final-phase assets:

- `data/raw/final/questions/questions.json`
- `data/raw/final/documents/`

## Commands

### Lint

`make lint`

Runs a lightweight compile check over `src/` and `tests/`.

### Test

`make test`

Runs local contract and helper tests.

### Normalize

`make normalize`

Runs Pass 1 of the corpus compiler: processes raw Datalab JSON sidecars into structured per-document packages under `compiled/`. Preserves block metadata, section hierarchy, and page roles.

### Enrich

`make enrich`

Runs Pass 2 of the corpus compiler: sends compiled documents through Kanon 2 Enricher and Universal Classifier for legal segmentation, entity extraction, and concept tagging. Requires `ISAACUS_API_KEY`.

### Build DB

`make build-db`

Builds the retrieval SQLite database (`retrieval.sqlite3`) from compiled data. Populates FTS5 tables and sqlite-vec embeddings.

### Dev

`make dev`

Runs the full pipeline on a 10-question slice for `PHASE` and writes a dev submission artifact. Uses PipelineAnswerer with hybrid search, SearchPlanner, page selection, and answer generation.

### Full Submission

`make submission`

Builds the full local `submission.json` plus `code_archive.zip` for `PHASE` without submitting to the platform. Uses the same PipelineAnswerer as `make dev`.

### Eval

`make eval`

Scores the default submission artifact against the gold manifest for `PHASE`. Reports deterministic accuracy and grounding metrics by answer type.

### Eval Retrieval

`make eval-retrieval`

Scores retrieval-only grounding (no LLM answer generation). Measures F-beta, recall, precision for page selection against gold pages.

### Retrieval Tuning

Cache planner and embedding calls once, then sweep retrieval configs quickly:

```bash
make cache-plans
make tune
make tune TUNE_ARGS="--ablate"
make tune TUNE_ARGS="--tune-weights"
make tune TUNE_ARGS="--tune-k"
make tune TUNE_ARGS="--full"
make tune TUNE_ARGS="--rrf-scoped-vec 4.0 --detail"
make tune TUNE_ARGS="--breakdown"
```

`scripts/cache_plans.py` writes `artifacts/cache/plans.json`. `scripts/tune_retrieval.py` precomputes raw retrieval sources, then replays fusion, boosting, diversity, and K selection for fast iteration.

Useful knobs:

- RRF weights: `--rrf-fts`, `--rrf-section-vec`, `--rrf-article`, `--rrf-scoped-vec`, `--rrf-scoped-fts`
- K values: `--k-fallback`, `--k-law`, `--k-case-floor`, `--k-other-floor`
- Modes: `--ablate`, `--tune-weights`, `--tune-k`, `--full`, `--detail`, `--breakdown`

Interpretation rule: recall matters most because missing gold pages costs much more than extra pages. Compare F-beta only after checking recall and perfect-recall counts.

### Hosted Parsing

`export DATALAB_API_KEY=...`

Hosted Datalab Marker parsing is triggered during the normalize step when raw parser sidecars need refreshing.
Raw parser sidecars preserve the original `chunks`, `metadata`, and top-level parser `markdown` under `artifacts/runtime/<phase>/parser_raw/`.
Set `DATALAB_MODE=balanced` or `DATALAB_MODE=accurate` in the environment if you want to change parsing mode.
The runtime auto-loads a local `.env` file when present. Fresh environments need hosted parsing before `make dev` or `make submission` because those commands reuse cached artifacts only and will not trigger hosted parsing.

### Corpus Normalization

`make normalize`

Rebuilds compiled per-document packages from cached raw parser sidecars. This does not call the hosted parser and should be the default way to regenerate the local corpus after parser capture.

## Standard Workflows

### Quick sanity check

1. `make lint`
2. `make test`
3. `make dev`

Use this after small local changes.

### Regression check

1. `make lint`
2. `make test`
3. `make dev`

Use this before trusting a bigger runtime or retrieval change.

### Full local build

1. `make submission`
2. inspect `artifacts/submissions/<phase>/submission.json`
3. inspect `artifacts/submissions/<phase>/code_archive.zip`

Use this before any real submission decision or after major contract-affecting changes.

## Working Contract Checklist

Before calling a run "valid", confirm:

- `questions.json` is treated as canonical for `answer_type`
- `boolean` answers serialize to JSON booleans
- `number` answers serialize as numbers only, with no units or currency text
- `date` answers serialize as `YYYY-MM-DD`
- deterministic unanswerable answers serialize as JSON `null`
- free-text answers stay within `1-3 sentences` and `280 characters`
- citations serialize as `retrieved_chunk_pages`
- page numbers are physical PDF pages, 1-based
- only pages actually used are cited
- multi-document grounding is allowed when the question truly needs it
- non-streaming pipelines set `ttft_ms = total_time_ms`
- telemetry includes timing, retrieval, usage, and model name

## Data Handling Rules

- Treat warm-up and final corpora as separate phases.
- Do not use questions during indexing. Indexing is document-only.
- OCR may be required because some PDFs contain scans or screenshots of text.
- Preview questions are not a substitute for the live challenge `GET /questions` output.

## Validation Loops

### Regression loop

- run `make dev` or `make submission`
- inspect weak answers and cited pages
- compare against previous artifacts when available

### Eval loop

- run `make eval` to score the latest submission against gold labels
- inspect failures by bucket, not only by top-line impression
- prefer artifact-backed comparison over prompt intuition

## Testing Strategy

Start small, then grow checks from repeated failures.

**Test types:**

- **Smoke:** phase data loads, one answer serializes correctly, telemetry shape is valid (use `make dev`).
- **Behavior:** answer-type formatting, telemetry contract, citation-page contract.
- **Eval:** regression on labeled subsets and scored slices.
- **Unit:** only for stable logic where isolation actually helps.

**Upgrade triggers:**

- Same bug twice -> regression test.
- Interface stabilizes -> behavior tests.
- Same review comment twice -> invariant or lint rule.
- Critical runtime logic -> tighter eval gate before merge.

## E2E Checks

- Can the runtime load local phase assets without manual patching?
- Can it build a valid `submission.json` for a small slice?
- Can it build the full local submission artifact?
- Does the code archive still include the expected repo materials?
- Do answer values and citations still satisfy the public contract?

## Debugging

- Reproduce in the smallest possible scenario.
- Query reality from logs, artifacts, and metrics over guessing.
- Inspect generated artifacts before guessing at model behavior.
- If the system keeps failing, add missing harness rather than hand-waving.

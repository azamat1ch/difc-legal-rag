# AGENTS.md

Agent-facing navigation and working rules for this repo.

## Current Project Stance

- Optimize for competition score first: contract correctness, grounding, deterministic accuracy, then free-text quality.
- Treat latency as important but secondary until the retrieval and evidence pipeline is stronger.
- The pipeline runtime (PipelineAnswerer) is the only answering path.
- Build local eval slices early so bigger pipeline upgrades can be trusted.
- Keep runtime, harness, and control plane separate.

## Navigation Map

- Public repo story and repo map: `README.md`
- Finished solution overview: `docs/solution.md`
- System architecture, stack, scoring model: `docs/architecture.md`
- Gold dataset and labeling/verifier workflow: `docs/gold-labeling.md`
- Challenge contract and scoring: `docs/challenge/brief.md`
- Eval plan and labeling strategy: `docs/evals/eval-plan.md`
- Gold dataset row shape and review rules: `docs/evals/gold-dataset-spec.md`
- Commands, validation, testing, and debugging: `docs/runbook.md`
- Organizer-derived reference material: `docs/challenge/source-notes/`

## Key Rules

- Read `docs/architecture.md` before changing a subsystem.
- No speculative features.
- Prefer organizer parity over abstractions that only feel nice locally.
- Do not let internal chunk IDs leak into the public submission contract.
- If results are weak or hard to trust, improve evals, traces, or artifact comparison instead of guessing.
- No `--no-verify`.
- No architecture-level changes without updating `docs/architecture.md`.
- Persist durable decisions in docs, not chat.
- Keep important signals in-repo, not only in chat.
- Do not add index README files under docs unless they carry real content. Top-level `README.md` and this file are the repo maps.
- Do not add `scripts/README.md`; script roles belong in the top-level `README.md`.
- Do not commit final-phase gold labels unless publication has been explicitly cleared. Keep the public checked-in manifest to warm-up labels.

## Commands

### Offline corpus compiler

- `make normalize` — Pass 1: parse raw Datalab JSON into structured compiled/ directories
- `make enrich` — Pass 2: run Kanon Enricher + Universal Classifier (needs ISAACUS_API_KEY)
- `make summarize` — Pass 2.5: generate page retrieval summaries via Gemini Flash (needs GEMINI_API_KEY)
- `make build-db` — Pass 3: build retrieval.sqlite3 with FTS5 + embeddings (needs ISAACUS_API_KEY for embeddings)

### Pipeline (hybrid search + page selector + extractor)

- `make dev` — build a 10-question submission (page selector + SearchPlanner enabled)
- `make submission` — build the full submission with code archive
- `make submit` — submit submission.json + code_archive.zip to the competition API (needs EVAL_API_KEY)
- `make submission-status UUID=<uuid>` — check status of a submitted submission

### Eval

- `make eval` — evaluate submission against gold manifest
- `make eval-retrieval` — retrieval-only grounding eval (no LLM)

### Shared

- `make lint` — compile-check `src/` and `tests/`
- `make test` — run local tests

## Module Map

```
src/agentic_legal_rag/
  cli.py              — CLI entrypoint
  config.py           — RuntimeConfig and .env loading
  models.py           — Question, AnswerResult, Block, Section, EnrichedPageRecord, DocumentMeta
  questions.py        — loads question set
  text_ops.py         — text operation utilities
  ingestion/
    normalizer.py     — Pass 1: Datalab JSON -> compiled/ (blocks, sections, pages)
    text.py           — shared text normalization (normalize_markdown, build_search_text)
    marker.py         — Datalab SDK integration (parsing, artifact I/O)
  enrichment/
    client.py         — IsaacusClient (enricher, classifier, embedder, extractor)
    enricher.py       — Pass 2a: Kanon 2 Enricher (entities, structure, doc type)
    classifier.py     — Pass 2b: Universal Classifier (concept tagging)
  retrieval/
    builder.py        — Pass 3: builds retrieval.sqlite3 (FTS5 + sqlite-vec)
    indexes.py        — entity index builder (entity_registry, entity_fts, article_index)
    search.py         — HybridSearcher (FTS5 + dense + scoped search + RRF fusion)
    search_planner.py — SearchPlanner (route + scope + decomposition + expansion)
    cache.py          — API response caching
  answering/
    pipeline.py       — PipelineAnswerer (route -> search -> select -> extract -> LLM)
    page_selector.py  — PageSelector (Qwen-3-235B, scored page selection)
    prompts.py        — modular SGR prompt system (per-type variants)
    llm.py            — CerebrasClient (Qwen-3-235B, JSON mode, backoff)
    extractive.py     — type coercion for extractor output (parse_boolean, dates, numbers)
  submission/         — contract serialization and code archive
  eval/               — scoring, comparison, slices, reports
```

## Script Map

- `scripts/generate_page_summaries.py` — Gemini page retrieval summaries
- `scripts/load_summaries.py` — load summaries into SQLite, rebuild FTS, optionally embed
- `scripts/eval_gold_labeler.py` — score labeler skill outputs against warm-up gold
- `scripts/cache_plans.py` — cache SearchPlanner outputs and query embeddings
- `scripts/tune_retrieval.py` — sweep retrieval weights, K matrices, and feature toggles
- `scripts/tune_page_selector.py` — cache/analyze selector scores and thresholds
- `scripts/tune_answer_llm.py` — cache/analyze answer-model outputs

## Working Pattern

1. Check `docs/solution.md`, `docs/architecture.md`, and `docs/runbook.md` for current public context.
2. Read only the docs relevant to the subsystem being changed.
3. Make the smallest high-leverage change that improves score or trustworthiness.
4. Validate with the smallest useful loop.
5. Record durable public changes in `docs/solution.md`, `docs/architecture.md`, or `docs/runbook.md`.

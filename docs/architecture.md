# Architecture

Single source of truth for the system design, stack, and scoring model. For the shorter public writeup, see `docs/solution.md`.

## Design Principles

The competition is primarily a retrieval-and-contract challenge, not a generation challenge.

**Winning priorities (in order):**

1. Contract-perfect outputs
2. Exact page-level grounding (multiplier on final score)
3. High deterministic accuracy (70% weight)
4. Short, grounded free-text answers (30% weight)
5. Acceptable per-question TTFT (sub-1s for 1.05x bonus)

**Runtime stance:**

- No live agents in the online path. Intelligence is baked into offline-compiled artifacts.
- Two-stage: offline corpus compiler + fast online hot path (<1s TTFT).
- PipelineAnswerer is the sole runtime; iterate on it directly.
- Submissions are too limited to use the platform as the main optimization loop.
- Self-evolution is centered on local harness metrics, not leaderboard-only feedback.

**Architecture constraints:**

1. The runtime remains runnable without the evolver or reviewer enabled.
2. The runtime must not depend on any control plane.
3. The submission boundary is hard: internal runtime structures may change, but public outputs must remain contract-correct.
4. Public outputs never expose internal chunk IDs or other internal-only identifiers.
5. Retrieval and answer generation preserve recoverable `(doc_id, page_number)` provenance sufficient to emit correct `retrieved_chunk_pages`.
6. Answer generation does not write directly to the public payload. It must pass through a contract-aware serialization or sanitization boundary first.
7. Warm-up and final corpora are handled as separate phases at config, indexing, and answering boundaries.
8. Eval code may score runtime behavior, but must not silently redefine contract truth separately from the challenge docs.
9. Meaningful runs produce persistent signals suitable for later comparison (artifacts, traces, logs, eval outputs).
10. The pipeline remains testable and well-instrumented so that regressions surface in local evals before reaching the platform.
11. Provider- or model-specific logic should stay behind explicit interfaces or adapters.

## Architecture Overview

Two phases: offline compiler builds a rich retrieval substrate, online pipeline queries it.

### Offline Compiler

| Pass | Command | Module | What it does |
|------|---------|--------|--------------|
| 1 — Normalize | `make normalize` | `ingestion/normalizer.py` | Datalab JSON to structured `compiled/` page + section records |
| 2a — Enrich | `make enrich` | `enrichment/enricher.py` | Kanon 2 Enricher: entity extraction, article refs, aliases |
| 2b — Classify | `make enrich --with-classifier` | `enrichment/classifier.py` | Universal Classifier (skipped by default, $7/run) |
| 2.5 — Summarize | `make summarize` | `scripts/generate_page_summaries.py` | Gemini 3 Flash: 300-600 char retrieval summaries per page (needs GEMINI_API_KEY) |
| 3 — Build DB | `make build-db` | `retrieval/builder.py` | SQLite DB with pages, sections, FTS5, sqlite-vec vectors, entity indexes. Auto-loads `page_summaries.json` if present. |

### Online Hot Path

Invoked via `make dev` or `make submission`.

3 LLM calls: SearchPlanner → PageSelector → Answer LLM.
Planner and embedding run in parallel (~250ms wall time for both).

```
Question
  |
  v
SearchPlanner LLM  (Qwen-3-235B via Cerebras, ~250ms)
  |  → route: CASE / LAW / MULTI_DOC / OVERLAP / GENERAL
  |  → case_numbers, law_references → target_doc_ids (resolved)
  |  → answerable: normal / off_topic (short-circuit, 2 categories only)
  |  → question_focus: 3-5 word info need for selector
  |  → needs_last_pages: inject last page for date/registrar questions
  |  → decomposition: per-case sub-queries (max 4, FTS-only)
  |  → expansion: 1-2 FTS keyword queries (rewrite + vocab variant)
  |  → primary_query, needs_title_pages (computed deterministically, not LLM)
  |  Runs in parallel with embed_query() via ThreadPoolExecutor
  |  Regex fallback on LLM failure
  v
[Short-circuit if general_knowledge_or_off_topic → null + empty citations]
  v
Hybrid Search  (FTS5 + section_vec + page_vec + article_lookup + scoped_vec)
  |            (up to 5 sources per query, RRF fusion k=60)
  |            (scope_doc_ids from planner enables scoped search)
  v
Score-Boost from Plan  (decomposition + expansion sub-queries, FTS-only)
  |                     (existing results boosted, novel results added at lower weight)
  v
Target Doc Rescue  (law route only — promote underrepresented target-doc pages)
  |                 (scoped FTS + vector rescue, one-way safe)
  v
Multi-doc Diversity  (min 2 pages per referenced case, for MULTI_DOC/OVERLAP)
  v
Adaptive Top-K pages  (per-(route, answer_type) K matrix, 30 cells, then dedup)
  |                     (corpus scan: K=75, skip selector)
  v
Title + P2 Injection  (p1 from each target doc; p2 for MULTI_DOC/OVERLAP/LAW)
  v
Last Page Injection  (when needs_last_pages=true, inject last page per target doc)
  v
Page Selector LLM  (Qwen-3-235B, scores each page 0-10)
  |                  (per-(route, answer_type) score threshold matrix, 16 tuned cells)
  |                  (threshold=0 cells skip selector; corpus_scan skips selector)
  |                  (receives route, target_doc_ids, question_focus, retrieval_summary)
  v
Answer LLM  (Qwen-3-235B, SGR prompts, JSON mode)
  |          (proof_plan: CITE/SKIP per excerpt)
  |          (answerable: false → null answer + empty citations)
  |          (used_excerpts → citation derivation)
  v
Contract Serialization
```

## Module Map

```
src/agentic_legal_rag/
  cli.py                — CLI entrypoint (normalize, enrich, build-db,
                          build-submission, eval, eval-retrieval, eda, manifest)
  config.py             — RuntimeConfig and .env loading
  models.py             — Question, AnswerResult, Block, Section, EnrichedPageRecord, DocumentMeta
  questions.py          — loads question set
  text_ops.py           — text operation utilities
  ingestion/
    normalizer.py       — Pass 1: Datalab JSON -> compiled/ (blocks, sections, pages)
    text.py             — shared text normalization (normalize_markdown, build_search_text)
    marker.py           — Datalab SDK integration (parsing, artifact I/O)
  enrichment/
    client.py           — IsaacusClient (enricher, classifier, embedder, extractor)
    enricher.py         — Pass 2a: Kanon 2 Enricher (entities, structure, doc type)
    classifier.py       — Pass 2b: Universal Classifier (concept tagging)
  retrieval/
    builder.py          — Pass 3: builds retrieval.sqlite3 (FTS5 + sqlite-vec)
    indexes.py          — entity index builder (entity_registry, entity_fts, article_index)
    search.py           — HybridSearcher (FTS5 + dense + scoped search + RRF fusion)
    search_planner.py   — SearchPlanner (Qwen-3-235B, single LLM call: route + scope + decompose + expand)
    cache.py            — API response caching
  answering/
    pipeline.py         — PipelineAnswerer (planner -> search -> select -> LLM)
    page_selector.py    — PageSelector (Qwen-3-235B, scored page selection, threshold matrix)
    prompts.py          — modular SGR prompt system (SYSTEM_BASE, TYPE_RULES, SGR_SCHEMA, proof_plan)
    llm.py              — CerebrasClient (Qwen-3-235B, JSON mode, used_excerpts, backoff)
    extractive.py       — type coercion (parse_boolean, dates, numbers)
  submission/
    builder.py          — iterates questions, writes submission.json, builds code_archive.zip
    contract.py         — answer sanitization, telemetry and page-bound validation
    arlc/               — vendored starter-kit serializer and telemetry helpers
  eval/
    scorer.py           — per-question scoring against gold manifest
    slices.py           — diagnostic slices (contract, retrieval, answer, challenger)
    report.py           — table and JSON report renderers
    loader.py           — loads submission artifacts and gold manifests
    types.py            — PageRef, GoldRow, EvalResult types
```

## Current State

Challenge scale: 300 docs, 4,056 pages, 900 final questions. The public repo keeps the runtime and warm-up eval assets; private final labels and generated artifacts are intentionally not checked in.

| Component | Status |
|-----------|--------|
| Pass 1 — Normalize | Done (300 docs, 4,056 pages) |
| Pass 2a — Enricher | Done (300 docs) |
| Pass 2b — Classifier | Done, skipped by default |
| Pass 2.5 — Summarize | Done (4,056/4,056 pages, Gemini 3 Flash) |
| Pass 3 — Build DB | Done (FTS5 5/5 columns, section + page + summary vectors 1792-dim) |
| SearchPlanner | Done (route, scope, decomposition, and expansion in one LLM call) |
| law_title_index | Done (enricher titles primary + regex fallback, 872 entries, 227 docs, 3-level fuzzy resolver) |
| Adaptive K | Done — per-(route, answer_type) K matrix, 22 cells (6th run), fallback=14 |
| Scoped search | Done (scoped_vec 1.0, triggered by planner target_doc_ids) |
| RRF weights | Tuned (4th run): fts=0.5, section_vec=0.5, page_vec=0.5, scoped_vec=1.0, article=1.0 |
| Page selector | Done (Qwen-3-235B, per-cell score threshold matrix, 16 tuned cells, retrieval_summary context) |
| SGR prompts | Done (6 type-specific variants, proof_plan CITE/SKIP, answerable field) |
| LLM citation reporting | Done (used_excerpts → citations, answerable=false → empty citations) |
| FTS5 retrieval_summary | Done (4,056 pages, weight 2.0) |
| Page vectors | Done (page_vectors, RRF weight 0.5) — replaced summary_vec in 4th tuning run |
| Adversarial short-circuit | Done (planner `answerable` 2-way: normal, off_topic→short-circuit) |
| Target doc rescue | Done (law route only, post-fusion scoped FTS + vector rescue, one-way safe) |
| Last page injection | Done (planner `needs_last_pages`, inject last page from target docs) |
| K matrix | Done (22-cell route×answer_type matrix, 6th run, fallback K=14) |
| Question focus | Done (planner `question_focus` 3-5 words, passed to PageSelector) |
| Null/refusal unification | Done (null for deterministic types, EVALUATION.md refusal text for free_text) |
| Metadata filters (doc_type, concept_tags) | Stored but not wired as boosts |

## Stack Decisions

### Parsing: Marker (Datalab hosted)
Already working. Rich block metadata. No reason to switch.

### Legal Enrichment: Isaacus Kanon 2
- **Enricher** ($3.50/M tokens): entity extraction, segmentation, article refs
- **Universal Classifier** ($1.00/M tokens): concept tagging, offline only, skipped by default ($7/run)
- **Answer Extractor** ($1.50/M tokens): extractive QA, hint for LLM
- **Embedder** ($0.35/M tokens): 1792-dim, #1 on Massive Legal Embedding Benchmark

### Entity Indexes (in retrieval.sqlite3)
- **entity_registry**: parties, judges, defined terms with normalized names
- **article_index**: article_ref → (doc_id, page_number) (1.0 RRF weight, document-scoped)
- **case_index**: built at runtime from all page text

### Generation: Cerebras LLM
- Model: `qwen-3-235b-a22b-instruct-2507` (paid tier)
- JSON mode, SGR prompts, used_excerpts for citation tracking
- Exponential backoff on 503/429 errors

### Page Selector: Cerebras LLM
- Model: Qwen-3-235B (same as generation)
- Scores each page 0-10 on relevance to question
- Per-(route, answer_type) score threshold matrix (`_SELECTOR_SCORE`, 16 tuned cells, default=4)
- Threshold=0 cells skip selector entirely; corpus_scan also skips
- Receives `route`, `target_doc_ids`, `question_focus`, and `retrieval_summary` for richer context
- All-below-threshold → empty pages → null answer (no fallback to all pages)
- Structured prompt with per-answer-type and per-route scoring guidance

### Dense Retrieval: sqlite-vec
- In-process, brute-force KNN in same SQLite file as FTS5
- No Docker, no network hop, simpler archive
- <15ms search at corpus scale
- Section vectors (939, avg 2.5/page) — RRF weight 0.5
- Page vectors (4,056, one per page) — global page-level embeddings, RRF weight 0.5
- Summary vectors available but disabled (page_vec better in 4th tuning run)
- Scoped search: `vec_distance_cosine()` on regular `page_embeddings` table filtered by doc_id

## Scoring Model

**Formula:** `total = (0.7 * S_det + 0.3 * S_asst) * grounding * telemetry * ttft_mult`

| Component | Weight/Role | Practical implication |
|-----------|-------------|-----------------------|
| S_det | 70% of answer quality | Deterministic types need strict contract-compatible values |
| S_asst | 30% of answer quality | Free-text needs concise, grounded, judge-friendly wording |
| Grounding | Multiplier (F-beta β=2.5) | Recall matters more than precision; missing proof pages is expensive |
| Telemetry | Multiplier | Submission rows must preserve the organizer telemetry contract |
| TTFT | Multiplier | Speed helps only after answer and grounding quality are solid |

**TTFT bands:** <1s→1.05x, <2s→1.02x, <3s→1.00x, >3s→<1.0x

**Grounding model:**
- Official grounding is judged at the page level
- Final submission must use `retrieved_chunk_pages`
- Internal chunks must preserve exact page provenance
- Only pages actually used should be cited
- Equivalent but non-gold pages may not count

## What Hasn't Been Tried Yet

- **Hypothetical questions (HyQ)** — per-page LLM-generated questions, embed as `hq_vectors`. Similar to summaries but question-aligned. Cost: ~$6 for 6000 pages.
- **2-hop article cross-references** — only fix for law cross-ref failures (Art 10 → Art 20(2), Art 61(2) on pages with zero keyword overlap). Parse primary article text, extract cross-refs, second lookup.
- **Merge page selector + answer into single LLM call** — sub-1s TTFT.
- **Metadata boosts** — wire `concept_tags`, `doc_type`, `has_monetary_amounts` as RRF weight adjustments.
- **Entity registry lookups** — direct party/judge matching.
- **HyDE** — embed hypothetical answer pages instead of query.

## Null and Unanswerable Handling

1. **Retrieval** — if no search results, early null
2. **Page selector** — may reduce to zero pages if none score above threshold
3. **LLM** — explicit null instruction in prompt for insufficient evidence
4. **Citations** — null/refusal answers emit empty `retrieved_chunk_pages`
5. **Serializer** — deterministic null is JSON `null`, free-text null is natural language refusal

## Cost Estimate

| Component | Cost |
|-----------|------|
| Kanon 2 Enricher (offline, once) | ~$15 |
| Kanon 2 Embedder (offline, once) | ~$3 |
| Gemini Flash summaries (offline, once) | ~$6 |
| Cache plans (offline, once per prompt change) | ~$1 |
| **Offline build total** | **~$25** |
| **Per submission run (900 Qs)** | **~$10** |

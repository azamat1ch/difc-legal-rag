# Agentic Legal RAG

Solo 3rd-place solution for the Agentic Legal RAG Challenge at Machines Can See 2026 / Dubai AI Week. The system also received the organizer's Retrieval Master recognition.

This repo contains the competition pipeline, evaluation harness, warm-up gold labels, and cleanup docs for a legal RAG system over the DIFC corpus.

For the technical writeup, read [docs/solution.md](docs/solution.md).

## At A Glance

- **Task:** answer legal questions over PDF documents with exact page-level grounding
- **Corpus:** 300 PDFs, 4,056 pages, 900 final questions
- **Answer types:** boolean, number, date, name, names, free text
- **Core metric pressure:** answer quality multiplied by grounding quality
- **Main approach:** planner-first hybrid retrieval, page-level evals, LLM page selection, schema-guided answer generation

## Pipeline

```mermaid
flowchart LR
    PDFs[PDF corpus] --> Parse[Marker / Datalab parsing]
    Parse --> Enrich[Isaacus Kanon enrichment]
    Enrich --> Summaries[Gemini page summaries]
    Summaries --> DB[(SQLite + FTS5 + sqlite-vec)]

    Q[Question] --> Planner[SearchPlanner]
    Planner --> Retrieval[Hybrid retrieval]
    DB --> Retrieval
    Retrieval --> Policies[Page policies]
    Policies --> Selector[PageSelector]
    Selector --> Answer[SGR answer model]
    Answer --> Submission[Validated submission row]
```

## What Is Included

- `src/agentic_legal_rag/` - Python package and runtime
- `src/agentic_legal_rag/retrieval/` - SearchPlanner, hybrid search, index builder
- `src/agentic_legal_rag/answering/` - PageSelector, prompts, final answer pipeline
- `src/agentic_legal_rag/submission/` - submission serialization and contract checks
- `src/agentic_legal_rag/eval/` - local scoring and diagnostics
- `data/processed/labels/warmup_gold_manifest.jsonl` - public warm-up gold labels
- `.claude/skills/` - labeling and verifier skills used to build the eval loop
- `tools/manifest_viewer.py` - local UI for auditing gold labels
- `scripts/` - rebuild, labeling-eval, cache, and tuning utilities
- `tests/` - unit tests for pipeline behavior

Final-phase gold labels are intentionally not included. They contain final question answers and page references, so the public repo keeps the warm-up manifest as the reproducible example.

## Key Docs

- [docs/solution.md](docs/solution.md) - solution writeup
- [docs/architecture.md](docs/architecture.md) - detailed architecture
- [docs/gold-labeling.md](docs/gold-labeling.md) - labeling and verifier workflow
- [docs/runbook.md](docs/runbook.md) - setup, commands, validation, tuning
- [docs/challenge/brief.md](docs/challenge/brief.md) - challenge contract summary

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -e .
cp .env.example .env
```

Set API keys in `.env` as needed:

- `DATALAB_API_KEY`
- `ISAACUS_API_KEY`
- `CEREBRAS_API_KEY`
- `GEMINI_API_KEY`
- `EVAL_API_KEY`

## Common Commands

```bash
make lint
make test
make normalize
make enrich
make build-db
make dev
make submission
```

Raw PDFs, generated SQLite databases, caches, submissions, and final-phase labels are not tracked. Rebuilding the full pipeline requires the competition data and paid API access.

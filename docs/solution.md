# Solution

This was a retrieval-first legal QA system built for a benchmark where page-level grounding was a multiplier. If the system missed the proof pages, answer quality barely mattered.

The system placed 3rd overall in the Agentic Legal RAG Challenge at Machines Can See 2026 / Dubai AI Week and received the organizer's Retrieval Master recognition.

## Competition Context

The final phase had 300 DIFC legal PDFs, 4,056 pages, and 900 questions. The answer contract covered six types: boolean, number, date, name, names, and free text.

The scoring model rewarded four things at once:

- exact deterministic answers
- free-text quality judged on correctness, completeness, grounding, confidence, and clarity
- exact document-page grounding
- valid telemetry and low latency

Grounding was the brutal part. It multiplied the answer score, and the F-beta metric weighted recall heavily. Missing a required page hurt much more than carrying one extra page.

## Core Bet

The useful bet was not "use a better LLM." The useful bet was to make the whole system measurable.

I built the eval loop first:

1. Create local gold labels with separate labeler and verifier agents.
2. Cache intermediate outputs.
3. Score retrieval, page selection, citations, and answers separately.
4. Tune only against failures that showed up in those evals.

This made the pipeline closer to an ML system than a normal RAG app. Change something, measure where it helps, keep it only if it improves the score without breaking another component.

## Gold Labels

The final phase allowed only two public submissions, so leaderboard-only iteration was not enough. Local labels had to be good.

The labeling loop used Claude Code skills:

- deterministic labeler for boolean, number, date, name, and names
- free-text labeler focused on phrase-level grounding
- grounding verifier that tried to break every page citation
- free-text verifier that checked the five LLM-judge criteria
- final audit pass for answer plus grounding consistency

The point was separation of incentives. The labeler tries to answer. The verifier assumes the labeler missed something. That caught wrong pages, missing pages, overconfident answers, and ungrounded free-text phrases.

## Offline Pipeline

The offline compiler builds the retrieval substrate once:

1. Parse PDFs with Marker through the Datalab SDK.
2. Normalize pages, blocks, sections, and document metadata.
3. Enrich documents with Isaacus Kanon 2 for legal entities, structure, and article references.
4. Generate page summaries with Gemini Flash.
5. Build `retrieval.sqlite3` with SQLite, FTS5, sqlite-vec, article indexes, and law title indexes.

The database is generated and not tracked in git.

## Online Pipeline

The hot path uses three LLM calls:

1. SearchPlanner
2. PageSelector
3. Answer generation

The planner and embedding call run in parallel. Everything around them is retrieval policy, scoring logic, and contract serialization.

```text
Question
  -> SearchPlanner
  -> hybrid search
  -> route-specific rescue and injection rules
  -> adaptive top-k
  -> PageSelector
  -> schema-guided answer model
  -> validated submission row
```

## Retrieval

Retrieval fused five sources with reciprocal rank fusion:

1. FTS5 over page text, aliases, summaries, entities, and article references
2. Section-level dense vectors
3. Page-level dense vectors
4. Article reference lookup
5. Document-filtered dense search scoped by the planner

Document-filtered dense search was the biggest retrieval win. Once the planner identified likely target documents, dense search ran inside that slice instead of across the whole corpus.

## Routing And Policies

One global top-k was too blunt. The final system used a route and answer-type matrix:

- case + name questions use a small page budget
- law + free-text questions need a larger budget
- overlap questions need document diversity guarantees
- corpus-scan questions need recall-first behavior

The same idea drove page injection and rescue policies. Some evidence is structural: title pages, first pages, last pages, formal order pages. Dense retrieval can miss those because they are repetitive or keyword-heavy. The policy layer injected them when the planner indicated they were likely needed.

## Answer Generation

The answer model used schema-guided reasoning. It emitted JSON with:

- question analysis
- evidence assessment
- answerability decision
- final answer
- CITE or SKIP decision for each excerpt

Only excerpts marked as CITE became `retrieved_chunk_pages`. That kept citations closer to the actual proof set instead of dumping every retrieved page into telemetry.

## What Worked

- Eval-first development
- Gold labels built with separate labeler and verifier loops
- Component evals for retrieval, selector, citations, and answer quality
- Planner-first retrieval
- Five-source RRF fusion
- Document-filtered vector search
- Query decomposition and expansion
- Route and answer-type K matrix
- Page injection for structural evidence
- Schema-guided answer generation
- CITE/SKIP proof plan for citations

## What Failed

- Cross-encoder rerankers favored keyword-heavy cover pages.
- Section and enriched chunk retrieval did not beat page-level retrieval.
- Parallel per-document selection was expensive and lost global comparison.
- Deterministic extraction became brittle on edge cases.
- Fully autonomous tuning drifted into overfit heuristics without human review.

## Takeaway

The project worked because retrieval, evals, and constraints reinforced each other.

The online system was not a giant agent. It was a measured pipeline with LLM judgment at the few points where it helped: planning, page selection, and grounded answer synthesis.

The broader lesson is that self-improving agents need hard evals and tight constraints. Without those, they mostly optimize their own story about the system.

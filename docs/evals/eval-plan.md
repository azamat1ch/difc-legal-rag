# Eval Plan

Strategy for gold labeling, verification, and evaluation across both warm-up and final phases.

## Gold Workflow Pointer

The labeling assets, skill inventory, manifest viewer, and publish-safety notes live in `docs/gold-labeling.md`.

This file keeps the evaluation strategy: lessons from warm-up, grounding rules, practical buckets, derived eval slices, submission-budget rules, and external-data boundaries. Historical sprint handoffs and prompt scratch work are intentionally omitted from the public repo.

### Key Lessons from Warmup Labeling

1. **Split deterministic and free-text.** Det is page-audit-only (answer known correct). FT is answer-quality + grounding-alignment. One prompt can't do both well.
2. **Grounding alignment > answer quality.** Making an answer more "complete" often breaks grounding by introducing phrases not on the cited pages. Optimize for alignment first.
3. **Adversarial prompts need specific targets.** Generic "find problems" doesn't work (round 4 predicted 150/150 vs platform's 121/150). The prompt must specify WHAT to look for.
4. **The judge sees only gold pages.** All grounding must be verified against the specific pages the judge sees, not "the corpus" in general. This is the single most important fact.
5. **0/0.5/1 scoring > binary.** Finer granularity surfaces borderline failures that binary hides.
6. **Batch structure matters.** File I/O paths, question index params, pages_to_review with GOLD/RETRIEVED tagging — these make subagent-driven auditing scalable to 900 questions.
7. **Organizer clarifications should change labeling behavior, not just docs.** In particular: use the minimal sufficient proof set, use `[]` for absence-based answers when no specific page directly answers the question, treat 280 chars as a soft target, and verify confidence calibration for free-text.

Canonical row shape and review rules: `docs/evals/gold-dataset-spec.md`.

## Grounding Principles

Discovered across 6 audit rounds on the warmup set. These generalize to the final phase.

### Page-level grounding

- **Minimal sufficient proof set:** cite the smallest page set you would show a skeptic to justify the answer.
- **Date of Issue:** formal registrar signature block (usually p2-3), NOT header/masthead date on p1.
- **Judge/party questions:** cite pages where the name actually appears, not caption-only pages.
- **False overlap questions:** cite minimally but fully across ALL sub-documents needed to prove no overlap.
- **True overlap questions:** cite only pages proving the match (minimal).
- **"All documents" phrasing:** platform expects pages from every sub-document in the case.
- **Article spanning:** if an article continues on the next page, cite both pages.
- **Cross-references:** "subject to Article X" — trace and check if the referenced page should be in the gold set.
- **Off-by-one:** verify content is actually on the page number cited, not shifted by parsing.
- **Absence-based answers:** if the answer depends on absence from the corpus, or no specific page directly answers the question, `retrieved_chunk_pages = []` is the accepted convention. Even when a title page identifies a law's scope, the platform treats "topic X is absent from this law" as absence-based unless a specific page directly proves the negative.
- **False is not always empty:** if a specific page directly establishes the answer or the relevant scope, cite it even when the final answer is `false`.
- **Cross-reference pages are usually NOT in the golden set:** if Article X says "subject to Article Y", the platform likely only expects the page with Article X, not Article Y. The answer value lives on Article X's page; the cross-referenced articles are secondary. Apply the organizer rule: pages not required for the reference answer are not included.

### Free-text grounding alignment

The LLM judge checks answer text against the **retrieved pages only**. If our answer says something not on the gold pages, it's ungrounded — even if it's factually correct.

Common failure patterns:
- Law names not on article pages (pages say "this Law", we say "Law No. 2 of 2018")
- "Article X" when pages use numbered sections ("6. Commencement")
- Paraphrases ("must" vs "shall", "max" vs "not exceeding")
- Past tense ("was refused") vs source present tense ("is refused")
- Adding full entity names when page only uses abbreviations

**Fix strategy:** go phrase-by-phrase through the answer and find exact supporting text on a gold page. If a phrase has no support, either rewrite using gold page vocabulary or add the page that contains the full form.

**Organizer clarifications that affect FT labeling:**
- `280` characters is a **soft target**, not an automatic failure threshold. Optimize for grounded completeness first, then compress.
- The judge tends to prefer concise answers, so avoid fluff that does not improve correctness, completeness, grounding, confidence calibration, or clarity.
- Confidence calibration matters: answer directly when the source is clear, acknowledge uncertainty when the source is partial or ambiguous, and state absence clearly when the information is not in the corpus.
- **Adversarial/unanswerable answers must NOT add factual claims.** With empty gold pages, any factual statement is ungrounded. **Confirmed by sub 7:** changing 4 adversarial answers from short refusals ("There is no information about X") to explanatory refusals ("DIFC Courts do not have jury trials. Case X was decided by a judge.") dropped assistant from 0.840→0.793. The "why" context was penalized as ungrounded since no pages support claims about DIFC jurisdiction. Keep adversarial answers as minimal meta-statements about absence only.

## Practical Question Buckets

More useful for system design than `answer_type` alone.

| Bucket | Final % | Typical tasks | Desired runtime behavior |
|--------|---:|---|---|
| Law and document extraction | 40% | article booleans and numbers, law metadata, enactment dates | retrieve at page level, detect cited article, answer from narrowest matching page span |
| Case party extraction | 18% | defendant, claimants, party counts | parse caption blocks on title or first pages |
| Case outcome summaries | 16% | application result, court order, final ruling | boost first/last pages, prefer order sections |
| Cross-case overlap | 12% | shared parties, shared judges | extract structured case metadata, answer from set overlap |
| Case comparisons | 9% | earlier issue date, higher claim value | extract dates and claim-value hints, compare structured fields |
| Adversarial or unanswerable | 4% | jury, parole, plea bargain, Miranda rights | detect unsupported premises, return null/refusal with empty citations |

## Derived Eval Slices

The full gold set produces smaller eval surfaces for faster iteration.

| Slice | Coverage | Notes |
|---|---|---|
| Contract slice | all 6 `answer_type` values, null behavior, telemetry shape | fast contract validation |
| Retrieval slice | title-page law-number, first/last-page outcome, cross-case overlap, 3+ unanswerable | gold `(doc_id, page_number)` sets |
| Answer slice | exact deterministic + representative free-text with reference answers | type-specific normalization |
| Challenger slice | hardest multi-hop, adversarial, hard-to-ground free-text | compare serious candidate runtimes |

## Submission Budget Rules

- Never spend a submission to answer an uncertainty that can be tested locally.
- Make each submission represent a meaningful candidate, not a trivial cleanup pass.
- Log hypothesis, delta, and outcome after each submission.
- Keep a "last known good" submission for safety.

## Platform Feedback Strategy

Platform submissions can help infer malformed telemetry, grounding collapse, deterministic formatting problems, and TTFT reporting issues. They cannot efficiently teach exact page golds for every question or detailed free-text weaknesses.

## External Data Strategy

Allowed: public OCR/parsing tools, public embedding/reranking models, public legal benchmarks for model selection, public normalization resources for entity cleanup.

Not allowed: mixing external corpora into the retrieval index, using questions during indexing, depending on hidden/unreproducible systems.

Safe principle: external data may improve tooling, model choice, and normalization, but final evidence must come from the phase corpus.

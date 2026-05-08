# Gold Dataset Spec

Date: 2026-03-13

Purpose: define the canonical row shape and review rules for the checked-in warm-up manifest and any private final manifest kept outside the public repo.

This document is stable by design. It defines the data contract, not labeling progress or sprint state.

## Canonical Row Shape

Each question should have one canonical record with exactly these fields:

| Field | Meaning |
| --- | --- |
| `question_id` | exact dataset question id |
| `question_text` | original question text |
| `answer_type` | canonical answer type from `questions.json` |
| `bucket` | practical system-design bucket from `docs/evals/eval-plan.md` |
| `answerability` | `answerable`, `unanswerable`, `adversarial`, or `ambiguous` |
| `gold_answer` | final trusted answer in contract-compatible form |
| `gold_primary_pages` | minimal page set we would ideally cite |
| `gold_support_pages` | broader acceptable support set when the answer is genuinely multi-page |
| `reference_free_text` | short reference answer or key facts for `free_text` questions |
| `notes` | ambiguity, extraction caveats, or reasoning notes |
| `label_confidence` | `high`, `medium`, or `low` |
| `review_status` | `drafted`, `verified`, `audited`, `ambiguous`, `flagged`, or `needs_review` |

Keep the canonical manifest minimal.
Do not add extra helper fields to the checked-in gold file unless this spec is updated first.

## Page Reference Shape

`gold_primary_pages` and `gold_support_pages` must use the same explicit structure:

```json
[
  {
    "doc_id": "example.pdf",
    "page_numbers": [6]
  }
]
```

Rules:

- `doc_id` must match the organizer PDF file identifier exactly.
- `page_numbers` must use physical PDF page numbers and be 1-based.
- `gold_primary_pages` is the minimal page set we would ideally want the runtime to cite.
- `gold_support_pages` is always empty `[]` in practice — only `gold_primary_pages` is used for grounding.
- Unanswerable or adversarial questions normally use empty lists for both page fields. If a free-text answer cites a page to explain that the requested exact information is not stated, classify the row as answerable or ambiguous rather than unanswerable.

## Minimal Record Examples

Deterministic answerable example:

```json
{
  "question_id": "example-question-id",
  "question_text": "Under Article 8(1) of the Operating Law 2018, is this permitted?",
  "answer_type": "boolean",
  "bucket": "law_and_document_extraction",
  "answerability": "answerable",
  "gold_answer": true,
  "gold_primary_pages": [
    { "doc_id": "operating-law-2018.pdf", "page_numbers": [6] }
  ],
  "gold_support_pages": [],
  "reference_free_text": "",
  "notes": "Article 8(1) states this directly.",
  "label_confidence": "high",
  "review_status": "verified"
}
```

Unanswerable deterministic example:

```json
{
  "question_id": "example-unsupported-id",
  "question_text": "Was the defendant advised of Miranda rights?",
  "answer_type": "boolean",
  "bucket": "adversarial_or_unanswerable",
  "answerability": "unanswerable",
  "gold_answer": null,
  "gold_primary_pages": [],
  "gold_support_pages": [],
  "reference_free_text": "",
  "notes": "Question premise is not supported anywhere in the corpus.",
  "label_confidence": "high",
  "review_status": "verified"
}
```

Free-text example:

```json
{
  "question_id": "example-free-text-id",
  "question_text": "What was the result of the application heard in case CFI 057/2025?",
  "answer_type": "free_text",
  "bucket": "case_outcome_summaries",
  "answerability": "answerable",
  "gold_answer": "The application was dismissed.",
  "gold_primary_pages": [
    { "doc_id": "CFI_057_2025.pdf", "page_numbers": [12] }
  ],
  "gold_support_pages": [],
  "reference_free_text": "Key facts: the court dismissed the application and made no order inconsistent with that outcome.",
  "notes": "Keep the answer short and outcome-focused.",
  "label_confidence": "medium",
  "review_status": "verified"
}
```

## Review Rules

- A row is not gold just because a strong model proposed it.
- A row becomes trusted only after the cited source pages were checked directly.
- `gold_primary_pages` should stay minimal and strict.
- `gold_support_pages` is always empty — all grounding pages go in `gold_primary_pages`.
- Unanswerable or adversarial questions should explicitly record empty retrieval support.
- Ambiguous questions should not be forced into fake certainty; keep notes and mark them clearly.

## Answer Rules By Type

| Type | Gold expectation |
| --- | --- |
| `boolean` | JSON `true` or `false`, or `null` if absent and organizer-valid |
| `number` | numeric only, no units or currency text |
| `date` | `YYYY-MM-DD` when fully known |
| `name` | one normalized string |
| `names` | normalized list; order is not part of the contract |
| `free_text` | short grounded answer (max 280 chars, 1-3 sentences); for unanswerable, a natural-language refusal statement (not `null`) per eval spec |

## Labeling Workflow Contract

1. Draft with strong external models or internal tools.
2. Verify against source pages.
3. Normalize to the public answer contract.
4. Save notes for anything non-obvious.
5. Keep the checked-in row in the minimal canonical shape above.
6. Promote to trusted gold only after verification.

## Evaluation Layers Derived From Gold

- Contract eval: formatting, `null`, telemetry shape, citation shape.
- Retrieval eval: exact or near-exact page-set comparison.
- Answer eval: deterministic correctness and free-text reference comparison.
- Challenger eval: hardest questions used to compare serious candidate runtimes quickly.

## What This Spec Does Not Do

- It does not define the current execution order.
- It does not track labeling progress.
- It does not choose the runtime design.

Those belong in `docs/evals/eval-plan.md` and the runtime docs.

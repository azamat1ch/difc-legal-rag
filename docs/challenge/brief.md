# Challenge Brief

Primary sources for this brief:

- `docs/challenge/source-notes/API.md`
- `docs/challenge/source-notes/EVALUATION.md`
- `docs/challenge/source-notes/webinar-qa.md`

Last synced: 2026-03-19

## Official Positioning

- International engineering competition for production-grade legal AI systems in the legal domain
- Part of the Machines Can See 2026 / Dubai AI Week ecosystem
- Benchmark-style challenge, not a hosted-app hackathon

## Competition Model

- This is an API-only competition.
- Teams run their own pipeline locally or on their own infrastructure.
- The platform does not call the participant system.
- Participants submit two artifacts:
  - `submission.json`
  - a runnable ZIP archive of the code

## Phase Structure

- Warm-up phase:
  - around 30 documents
  - 100 questions
  - **15** total submissions across the phase (increased from 10, announced 2026-03-16)
- Final phase:
  - around 300 documents
  - 900 questions in the starter-kit docs
  - 2 total submissions across the phase
  - **Final dataset release: March 20, 23:59 UTC** (was March 17)
  - **Submission deadline: March 22, 23:59 UTC** (was March 19)

Important:

- Warm-up and final corpora are separate and must be indexed independently.
- Warm-up `GET /questions` data is not the same as the earlier preview questions.
- As of 2026-03-13, the live warm-up API fetch succeeded and the repo now has:
  - `data/raw/warmup/questions/questions.json`
  - `data/raw/warmup/documents/documents.zip`
  - unpacked PDFs under `data/raw/warmup/documents/files/`

## Data Characteristics

- Documents are delivered as a ZIP archive of PDFs.
- The corpus includes heterogeneous PDFs, including scanned pages that may require OCR.
- The dataset is mainly DIFC legal and corporate material.
- Questions include deterministic extraction, free-text explanation, multi-document reasoning, and intentionally unanswerable cases.

## Answer Contract

Each question includes:

- `id`
- `question`
- `answer_type`

Deterministic answer rules:

- `boolean` -> JSON `true` / `false`
- `number` -> JSON number only, no currency text
- `name` -> JSON string
- `names` -> JSON array of strings
- `date` -> `YYYY-MM-DD`
- if information is absent for a deterministic question -> JSON `null`

Free-text answer rules:

- answer in short natural language
- organizer correction: target `1-3 sentences`, preferably within `280 characters`
- if information is absent -> explicitly say the information is unavailable

Normalization and evaluator details confirmed by organizers:

- `name` and `names` are normalized with `s.strip().lower()`
- numeric tolerance is `1%`
- if reference numeric value is `0`, prediction must be exactly `0`
- negative numeric references use `abs(reference)` for tolerance

## Telemetry Contract

Each answer includes telemetry with:

- `timing.ttft_ms`
- `timing.tpot_ms`
- `timing.total_time_ms`
- `retrieval.retrieved_chunk_pages`
- `usage.input_tokens`
- `usage.output_tokens`
- `model_name`

Important telemetry rules:

- `doc_id` is the PDF file identifier, not a human label
- page numbers are physical PDF pages, 1-based
- use only pages actually used to generate the answer
- multi-page answers should list all relevant pages
- multi-document answers may cite multiple PDFs
- if the answer depends on absence from the corpus, or no specific page directly answers the question, use an empty retrieval list
- provider-reported token usage is preferred when available
- malformed or missing telemetry applies a penalty

## TTFT Boundaries

- TTFT is self-measured inside the participant pipeline.
- TTFT starts when the question is received.
- Document download, preprocessing, OCR, indexing, and vectorization happen before that and are not part of TTFT.
- TTFT stops at the first token of the final answer returned to the user.
- Intermediate steps like query rewriting do not define TTFT, but their runtime still counts toward TTFT.
- If the final-answer stage races multiple models and returns the fastest final answer, that is allowed.
- If the pipeline is non-streaming, `ttft_ms` should equal `total_time_ms`.

## Grounding Model

- Grounding is evaluated against a predefined golden set of exact document-page references.
- The metric is weighted F-score with `beta = 2.5`, so recall matters much more than precision.
- Missing required evidence hurts much more than including extra pages.
- Equivalent but non-golden sources do not necessarily count.
- If the same text appears in multiple editions, only the specific source in the golden set counts.
- Pages with merely related or secondary information are not part of the golden set unless required for the reference answer.
- Organizer rule of thumb: cite the **minimal set of pages you would show someone to justify the answer**.
- "Minimal" is relative to the claim and the question scope, not to a single document.
- For questions referencing "full case files" or cross-document comparison, the minimal sufficient grounding may still require pages from all relevant documents.
- If the same fact appears on multiple pages, prefer the page where the local label or wording most explicitly matches what the question asks.

## Scoring

Final score:

`(0.7 * deterministic_score + 0.3 * assistant_score) * grounding * telemetry * ttft_factor`

Important score interpretations:

- grounding is a multiplier and can collapse otherwise good answers
- telemetry is a multiplier and penalizes malformed or missing telemetry
- TTFT is a relatively small multiplier compared with answer quality and grounding
- organizer clarification: TTFT uses the average of per-question modifiers, not a single modifier computed from one global average TTFT

## Evaluation Details Worth Remembering

- `free_text` is judged on 5 criteria: correctness, completeness, grounding, confidence calibration, and clarity/relevance.
- Free-text answers exceeding 280 characters are **not** automatically scored 0. The LLM judge evaluates the full text but tends to favor concise answers.
- Non-LLM approaches are allowed for deterministic questions. TTFT for non-LLM answers = full response time.
- `names` is not simple string equality. It is scored as a normalized set comparison, so order should not be treated as the contract.
- Empty citations are the accepted convention for absence-based answers, but not every `false` answer should be empty if a specific page directly supports the conclusion.
- grounding edge cases matter:
  - empty prediction plus empty gold -> `1.0`
  - empty prediction plus non-empty gold -> `0.0`
  - non-empty prediction plus empty gold -> `0.0`
- malformed telemetry applies a per-answer penalty factor of `0.9`.
- TTFT factor bands from the starter-kit evaluation doc are roughly:
  - `< 1000 ms` -> `1.05`
  - `< 2000 ms` -> `1.02`
  - `< 3000 ms` -> `1.00`
  - `> 3000 ms` -> below `1.00`

## Submission Essentials

- `question_id` in the submission must match the dataset question `id`.
- `architecture_summary` is optional and capped at `500` characters.
- the code archive is required alongside `submission.json`.
- the starter-kit API doc lists the code archive limit as `25 MB`.
- unknown `doc_id` values in telemetry are treated as malformed telemetry.
- submission is done through the platform API using the provided evaluation API key.

## Reproducibility and Allowed Systems

- Existing systems are allowed if they are reproducible.
- Public cloud APIs are allowed.
- Local open-source inference is allowed.
- Fine-tuned embeddings and LoRA are allowed.
- Hidden critical proprietary components are not acceptable.
- Rule of thumb from organizers: if the system can be published on GitHub without violating licenses, it is acceptable.
- Do not include real API keys in the submitted archive. Use `.env.example` or equivalent instructions.

## Anti-Gaming Signals

- Self-reported TTFT is audited indirectly, not blindly trusted.
- Organizer notes mention:
  - code audit for prize contenders
  - statistical analysis of telemetry anomalies
  - possible follow-up if reproduced latency differs materially from reported latency
- Private questions must not be used during indexing.

## Remaining Ambiguity

- Partial dates such as `YYYY` or `YYYY-MM` were asked about in Discord, but no organizer answer is recorded in the current source notes.

## Links

- Homepage: `https://agentic-challenge.ai/`
- Leaderboard: `https://agentic-challenge.ai/leaderboard`
- Terms: `https://platform.agentic-challenge.ai/files/terms_and_conditions.pdf`
- Privacy policy: `https://platform.agentic-challenge.ai/files/privacy_policy.pdf`

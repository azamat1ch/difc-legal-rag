# Webinar and Discord Clarifications

Source: user-provided webinar Q&A and organizer Discord replies

Status: delta-only note. The canonical repo-facing contract summary is `docs/challenge/brief.md`. Raw organizer-derived references live in this directory.

Date updated: 2026-03-19

## Keep As Non-Canonical Clarifications

- You may use an existing RAG system. It does not need to be built from scratch, but it must be reproducible.
- Private components are only acceptable if the full system can still be reproduced by the organizers. Hidden critical dependencies are not acceptable.
- Local inference with open-source models is allowed.
- Fine-tuning an embedding model and publishing it on Hugging Face is allowed.
- LoRA is allowed.
- Do not include real API keys in the archive. Use `.env.example` or clear setup instructions instead.
- A strong engineer should be able to run the archive and reproduce approximately the same results.
- Questions are assumed to be first seen when the pipeline receives them. Question-time preprocessing is not allowed. Document preprocessing is allowed.
- The older Discord phrase "retrieved chunk IDs" was later normalized by the starter kit into `retrieved_chunk_pages`. Treat the older wording as pre-starter-kit terminology, not the final schema.
- Participants host their own systems. No resource limits were announced in the Discord answer.
- The Discord answer said teams would have 48 hours after the private questions and full corpus are published, so preprocessing should be automated.
- Latency is self-measured inside the participant system and included in submission telemetry.
- No fixed evaluation region or data center was announced in the webinar clarification.
- The webinar clarification explicitly said network latency still matters from the user-facing speed perspective, even if it varies by setup.
- The webinar clarification said that if organizers later reproduce a strong solution and observe a significant latency difference, they may contact the team to clarify setup and conditions.
- Organizer clarification on TTFT: it is the first token of the final answer returned to the user, not the first token from any intermediate model step.
- Parallel fan-out is allowed if multiple final-answer model calls race and you return the winner, but TTFT must still include all prior internal work such as query rewriting and retrieval.
- Organizer anti-falsification note on TTFT: prize contenders undergo code audit, telemetry is checked with statistical anomaly analysis, and the small TTFT bonus is not worth disqualification risk.
- Grounding uses a predefined golden set of exact document-page sources. If the same information appears in multiple places, only the specific source in the golden set counts.
- Organizer example: if multiple editions contain the same law section, the golden set may include only the latest edition even if earlier editions contain the same text.
- Pages with secondary or related information that are not required for the reference answer are not included in the golden set.
- Organizer rule-of-thumb on reproducibility: if you can publish the solution on GitHub without violating licenses, it is acceptable.
- The webinar note said case codes are unique.
- Boolean answers should be JSON `true` / `false`, not strings like `"Yes"` or `"No"`.
- For number answers, return the numeric value only, without the currency text.
- For date answers, use ISO 8601 `YYYY-MM-DD`.
- Free-text format was later corrected by the organizers: it is **1-3 sentences**, max **280 characters**, not 1-3 paragraphs.
- The evaluator uses exact handling for numeric edge cases: if the reference number is `0`, the prediction must be exactly `0`; for negative numbers, the `1%` tolerance uses `abs(reference)`.
- String normalization for `name` and `names` is `s.strip().lower()`.
- The official warm-up questions are not the same as the earlier preview questions. Teams were told to wait for the live `/questions` endpoint.
- Using public Claude Code / Claude API based preprocessing is allowed if the full setup is reproducible and included clearly enough in the submitted archive.
- Indexing may use documents only. Using questions during indexing is prohibited.
- `retrieved_chunk_pages` may reference multiple documents. There is no restriction that grounding must come from only one PDF.
- Submission limits are total per phase and do not reset within the phase. Warm-up limit was increased from 10 to **15 submissions** (announced 2026-03-16). Final stage: 2 submissions.
- Organizer clarification on TTFT boundaries: document receipt, preprocessing, indexing, and vectorization happen before the TTFT stopwatch. TTFT starts when a question is received and stops at the first token of the final answer.

### Timeline (Updated 2026-03-16)

- **Final dataset release:** March 20, 23:59 UTC (was March 17)
- **Submission deadline:** March 22, 23:59 UTC (was March 19)
- Reason: new teams still registering, weekend activity window, extended warm-up (~1.5x longer).

### Non-LLM Answers Allowed (Confirmed 2026-03-17)

- Non-LLM approaches are explicitly allowed for deterministic questions.
- If no LLM is used, TTFT is interpreted as full response time (no streaming, response produced as a whole).
- Organizer rationale: reflects real-world hybrid system design; forcing LLM everywhere doesn't prevent overfitting since participants can wrap deterministic retrieval with a minimal LLM layer.
- Caveat from organizers: "this kind of optimization can easily become an overfit to the public dataset."

### Free-Text Length (Clarified 2026-03-16)

- Answers longer than 280 characters are **not** automatically scored 0 or truncated.
- The LLM judge evaluates the full response on independent criteria.
- However, the judge tends to favor concise answers. Too much "fluff" could result in worse scoring.
- Length does not affect most scoring criteria directly.

### Grounding Principle (Sergey, 2026-03-18)

- **Core rule:** "What pages would you show someone to justify your answer?" — the **minimal set** needed to support it.
- This is the principle used when constructing the golden set.
- Some subjectivity exists in annotation, but this rule of thumb is generally sufficient.
- "Minimal" is relative to the **claim being proved**, not to a single document. You do **not** need every occurrence of a fact, but you **do** need every page required to justify the answer at the scope asked by the question.
- For multi-case comparison questions (e.g., "was there any judge in both cases?"): cite pages from **all** relevant cases showing the judges. The grounding should reflect the full scope referenced in the question.
- For prompts that say "full case files" or otherwise require cross-document comparison, the minimal sufficient grounding may still span multiple PDFs if that is what it takes to prove the answer.

### Grounding for Absence / Negative Questions (Clarified 2026-03-18)

- If the document contains no information to answer the question, `retrieved_chunk_pages` should be **empty** (`[]`).
- This applies even to boolean questions where the answer is derived from the absence of information (e.g., "Does Law X deal with topic Y?" → `false` because no mention).
- This does **not** mean every `false` answer should use `[]`. If a specific page directly establishes the answer or the relevant scope, cite it; use `[]` when the answer depends on absence or when no specific page directly answers the question.
- Empty predicted + empty gold = grounding 1.0. This is the safe convention for unanswerable questions.
- Organizer quote: "if you believe the information is not present in the corpus, we've agreed to use an empty list."

### Date / Label Grounding (Clarified 2026-03-18)

- When a date appears on multiple pages (e.g., title page and registrar section), the golden set prefers the page where the label **explicitly matches the question wording** (e.g., "Date of issue:" label on the registrar page, not a date inferred from the title page).
- Organizer hint: "it is obvious which page fits question 'What is the date of issue' better" — the one with the explicit "Date of issue:" label.

### Dataset Construction (Clarified 2026-03-16)

- Questions were formulated to make it explicitly clear which part of the document should be used, even if information appears in multiple places.
- The intended source for grounding should be clear from the question itself.
- Annotators were instructed to eliminate ambiguity.

### Confidence Calibration (Detailed Example, 2026-03-17)

- **Clear answer in document** → respond directly and confidently.
- **Ambiguous / incomplete / partially covered** → explicitly acknowledge uncertainty (e.g., "Based on the available documents, it appears that...").
- **Not present in corpus** → state clearly rather than guessing.
- The evaluator penalizes **both** overconfident answers on uncertain info **and** unnecessarily hedged responses when the source is clear.
- Especially important in legal contexts where overstating certainty can be misleading.
- The score is determined by an LLM judge based on overall quality, not strict rules alone.

## Do Not Re-Treat As Canonical

These topics are already defined more precisely in the starter-kit docs and should be taken from there instead of from webinar/Discord paraphrases:

- submission JSON shape
- telemetry schema
- API endpoints
- TTFT measurement details
- scoring formula
- answer-type rules
- grounding behavior

## Notes On Canonical Conflicts

- The starter-kit evaluation doc says free-text answers are "1-3 paragraphs, max 280 characters". A later organizer correction said this should be read as **1-3 sentences, max 280 characters**. A further clarification (2026-03-16) confirmed that exceeding 280 characters does **not** automatically zero the score — the LLM judge evaluates the full text, but favors conciseness.
- The TTFT leaderboard column may show **median** rather than **mean**, despite documentation implying mean. Not officially confirmed.

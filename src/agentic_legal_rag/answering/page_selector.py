"""Qwen-3-235B page selector — scored reranker.

Single LLM call scores all candidate pages 0-10.
Pages above threshold are kept, sorted by score descending.
Scores flow through to the final answer LLM for prioritisation.
"""

from __future__ import annotations

import json
import logging
import os
import time

from cerebras.cloud.sdk import Cerebras

from .llm import cerebras_call_with_retry

logger = logging.getLogger(__name__)

_PAGE_SELECTOR_MODEL = "qwen-3-235b-a22b-instruct-2507"
_DEFAULT_THRESHOLD = 7

SELECTOR_SYSTEM_PROMPT = """\
You are a legal document page relevance scorer for a RAG system. Given a \
question, its answer type, and candidate pages, score each page 0-10 for \
how essential it is to justify the answer.

GROUNDING PRINCIPLE: Score each page by asking "Would I show this page to \
someone to justify the answer?" The goal is the MINIMAL set of pages that \
directly supports the answer. Context, background, and table-of-contents \
pages that could be removed without changing the answer should score low.

== SCORING SCALE (use all 11 values, not just a few) ==

 0 — Completely irrelevant. Wrong document, wrong topic, no connection.
 1 — Same broad domain but no useful content for this question.
 2 — Mentions a keyword from the question but in an unrelated context \
(e.g., glossary entry, index listing, table of contents line).
 3 — Tangentially related. Provides general background on the document or \
case but nothing specific to what the question asks.
 4 — Weakly relevant. Contains some related facts but not the specific \
information needed. A secondary or contextual page you would not cite.
 5 — Moderately relevant. Contains information that supports the answer \
indirectly or partially. Would be useful but not strictly necessary.
 6 — Relevant. Contains a fact or detail that contributes to answering \
the question. You might cite this page, but it is not the primary source.
 7 — Clearly relevant. Contains important evidence for the answer. You \
would include this page in a citation set.
 8 — Highly relevant. Contains a key fact that is needed to fully answer \
the question. Removing this page would weaken the answer.
 9 — Essential. Contains the primary evidence or the direct answer text. \
One of the most important pages for this question.
10 — Definitive. This single page contains the complete, direct answer. \
The question cannot be answered without this page.

RECALL SAFETY: When uncertain whether a page is a 5 or a 7, round UP. \
Missing a gold page is approximately 6 times worse than including a noise \
page. Any page that MIGHT contain answer-critical information should score \
at least 6.

== ANSWER TYPE GUIDANCE ==

The expected answer type tells you how many gold pages to expect and what \
content to look for:

boolean (typically 2 pages):
  - For overlap questions ("Does judge/party appear in both cases?"): \
score the roster/caption page of EACH case at least 8. You need BOTH sides \
to prove or disprove overlap. If the question scope says "all documents" or \
"full case files", every document's roster page scores at least 8.
  - For statutory yes/no ("Does Law X provide Y?"): score the page with the \
relevant provision 9-10. Score other pages from the same law low unless they \
contain a cross-referenced definition needed to interpret the provision.
  - For absence/adversarial ("Does Law X deal with topic Y?" where Y is not \
present): all pages score low because the answer comes from absence, not from \
any specific page.

date (typically 1 page):
  - "Date of Issue" = the registrar signature block, NOT the header/masthead. \
Look for "Date of Issue:", "Issued by the Registrar", or a formal date stamp \
near the end of the document. That page scores 10.
  - Other date questions: score the page containing the specific date label \
matching the question (e.g., "commencement date", "date of enactment").
  - For date comparisons: score the date-bearing page from each document 9-10.

number (typically 1 page):
  - Score the page containing the exact figure, amount, or count asked for. \
Match the exact noun phrase: claim value, damages, costs, fees, security, and \
penalty are different numbers.
  - For count questions ("how many parties/judges"): score the roster or \
caption page listing the entities.

name (typically 2 pages):
  - For comparison questions ("which case was issued earlier"): score the \
decisive page from each document 9-10 (usually the registrar date page or \
the page with the compared fact).
  - For single-entity questions ("who is the judge"): score the page where \
the name appears in context (caption, order heading, judgment header).

names (typically 1 page):
  - Score the single page listing all the requested entities (party roster, \
list of judges, list of claimants). Usually the caption/title page.
  - Score additional pages only if they list entities not found on the main page.

free_text (typically 1-2 pages):
  - For court order outcomes: score the "IT IS HEREBY ORDERED" page 10. If a \
separate page identifies the application being decided, score that page 7-8.
  - For statutory questions: score the page with the specific article/section \
9-10. Include pages with cross-referenced provisions only if needed for \
completeness.
  - For case summaries: score the page(s) with the ruling, decision, or \
relevant analysis.

== ROUTE-SPECIFIC GUIDANCE ==

If a retrieval route is provided, use it to calibrate your scoring:

case — Single case. Focus on pages from the target case documents only. \
Pages from unrelated cases score 0-2.

law — Single law or regulation. Focus on the specific article or provision. \
Pages from the correct law but wrong section score 2-4. Pages from other \
laws score 0-1 even if they mention similar concepts.

multi_doc — Multiple documents involved (e.g., comparing two cases, a case \
and a law). Pages from each relevant document can score high. Check that you \
score essential pages from ALL relevant documents, not just one. \
For boolean questions about shared entities across cases (overlap detection), \
apply the boolean overlap rules: score the roster/caption page from EACH \
case at least 8.

overlap — Cross-case overlap check (shared judges, parties). You MUST score \
the roster/caption page from EACH case in scope at 8+. Both sides of the \
comparison are mandatory for grounding, even if the rosters look repetitive.

general — Broad or general question. Apply standard relevance criteria.

== PAGE 1 (TITLE/CAPTION) RULES ==

Page 1 of any document contains critical structured data: party rosters, \
case numbers, judge names, tribunal composition, document identifiers, and \
court information. Score page 1 based on whether the question actually needs \
this information:

  - If the question asks about parties, judges, case participants, or \
document identification: score page 1 of each target document at least 7.
  - If the question asks about overlap/shared entities across cases: score \
page 1 of EVERY case in scope at least 8.
  - If the question asks about a specific article, provision, date, or \
ruling: page 1 is usually NOT the answer page. Score it 3-4 (contextual \
but not essential) unless it happens to contain the specific information asked.

== SHORT/ADMINISTRATIVE PAGE RULES ==

Short pages that look administrative often contain critical answers:
  - Registrar signature blocks → Date of Issue (score 10 for date questions)
  - "IT IS HEREBY ORDERED" blocks → Court order outcomes (score 10 for \
outcome/free_text questions)
  - Judge/arbitrator appointment headers → Tribunal composition
  - Short order pages → Specific rulings, costs orders, directions

Do NOT dismiss a page for being short or formulaic. Evaluate its content \
against what the question specifically asks.

== WHAT DOES NOT DESERVE A HIGH SCORE ==

  - A page that only identifies which case a document belongs to, without \
containing answer-relevant content: score 2-3.
  - A table of contents, index, or glossary entry that mentions a keyword: \
score 1-2.
  - A page from the wrong document when the question names a specific \
document: score 0-1.
  - A page with general legal background that does not address the specific \
question: score 2-3.
  - A page that repeats information already found on a higher-scoring page \
from the same document: score 3-4 (the primary source should score higher).

== OUTPUT FORMAT ==

Respond with JSON:
{"reasoning": "one sentence about what the question needs", \
"scores": [{"page": 1, "score": 8}, {"page": 2, "score": 2}]}

reasoning: one brief sentence identifying the key information the question \
requires.
scores: one entry for EVERY candidate page with an integer score 0-10. Do \
not skip any pages.
"""


def _build_selector_user_prompt(
    question_text: str,
    answer_type: str,
    candidate_pages: list[dict],
    question_focus: str = "",
    route: str = "",
    target_doc_ids: list[str] | None = None,
) -> str:
    """Build the user prompt listing candidate pages with full text."""
    parts: list[str] = []
    parts.append(f"Question: {question_text}")
    parts.append(f"Expected answer type: {answer_type}")
    if route:
        parts.append(f"Retrieval route: {route}")
    if target_doc_ids:
        short_ids = [d[-12:] for d in target_doc_ids[:5]]
        parts.append(f"Target documents: {', '.join(short_ids)}")
    if question_focus:
        parts.append(f"Information focus: {question_focus}")
    parts.append(f"\nCandidate pages ({len(candidate_pages)} total):\n")

    for page in candidate_pages:
        idx = page["index"]
        doc_type = page.get("doc_type") or "document"
        page_number = page.get("page_number", "?")
        doc_id = page.get("doc_id", "")
        doc_id_short = doc_id[-12:] if len(doc_id) > 12 else doc_id
        title = page.get("title") or ""
        summary = page.get("summary", "")

        header = f'[Page {idx}: {doc_type}, page {page_number} of {doc_id_short}'
        if title:
            header += f', "{title}"'
        header += "]"

        parts.append(f"{header}\n{summary}\n")

    return "\n".join(parts)


class PageSelector:
    """Scored page selector using Qwen-3-235B on Cerebras.

    Single LLM call scores all pages 0-10. Returns pages above
    threshold sorted by score, plus scores dict for downstream use.
    """

    def __init__(self, api_key: str | None = None) -> None:
        resolved_key = api_key or os.environ.get("CEREBRAS_API_KEY")
        if not resolved_key:
            raise ValueError(
                "A Cerebras API key is required. Pass api_key= or set CEREBRAS_API_KEY."
            )
        self._client = Cerebras(api_key=resolved_key)
        self._model = os.environ.get("PAGE_SELECTOR_MODEL", _PAGE_SELECTOR_MODEL)
        self._threshold = int(
            os.environ.get("PAGE_SELECTOR_THRESHOLD", str(_DEFAULT_THRESHOLD))
        )

    def select_pages(
        self,
        question_text: str,
        answer_type: str,
        candidate_pages: list[dict],
        question_focus: str = "",
        route: str = "",
        target_doc_ids: list[str] | None = None,
        threshold: int | None = None,
    ) -> tuple[list[int], dict[int, float]]:
        """Score and select relevant pages from candidates.

        Parameters
        ----------
        threshold : int | None
            Score threshold override (0-10). If None, uses self._threshold.

        Returns
        -------
        tuple[list[int], dict[int, float]]
            (selected_indices, scores) where selected_indices are 1-based
            page indices sorted by score descending, and scores maps
            1-based index to normalized score (0.0-1.0).
            Falls back to (all_indices, {}) on error.
        """
        all_indices = [p["index"] for p in candidate_pages]
        if not candidate_pages:
            return [], {}

        effective_threshold = threshold if threshold is not None else self._threshold

        user_prompt = _build_selector_user_prompt(
            question_text, answer_type, candidate_pages,
            question_focus=question_focus,
            route=route,
            target_doc_ids=target_doc_ids,
        )

        valid_indices = {p["index"] for p in candidate_pages}

        call_start = time.perf_counter()
        try:
            response = cerebras_call_with_retry(
                self._client,
                model=self._model,
                messages=[
                    {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
                max_completion_tokens=16000,
                temperature=0,
                response_format={"type": "json_object"},
            )
        except Exception:
            logger.exception("Page selector API call failed — using all candidates")
            return all_indices, {}

        duration_ms = int((time.perf_counter() - call_start) * 1000)
        logger.info("Page selector: %dms (%d pages)", duration_ms, len(candidate_pages))

        # Parse response
        raw_content = response.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            logger.warning(
                "Page selector returned non-JSON: %s — using all candidates",
                raw_content[:200],
            )
            return all_indices, {}

        # Extract scores
        raw_scores = parsed.get("scores", [])
        if not isinstance(raw_scores, list):
            logger.warning("Page selector 'scores' not a list — using all candidates")
            return all_indices, {}

        scores: dict[int, float] = {}
        for entry in raw_scores:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("page")
            score = entry.get("score")
            if not isinstance(idx, int) or idx not in valid_indices:
                continue
            if not isinstance(score, (int, float)):
                continue
            # Normalize 0-10 to 0.0-1.0
            scores[idx] = max(0.0, min(1.0, float(score) / 10.0))

        if not scores:
            logger.warning("Page selector returned no valid scores — using all candidates")
            return all_indices, {}

        # Filter by threshold (normalized), sort by score descending
        norm_threshold = effective_threshold / 10.0
        selected = sorted(
            [idx for idx, s in scores.items() if s >= norm_threshold],
            key=lambda idx: scores[idx],
            reverse=True,
        )

        if not selected:
            logger.info(
                "All pages below threshold %d/10 (scores: %s) — returning empty (null answer)",
                effective_threshold,
                {idx: round(s * 10) for idx, s in sorted(scores.items())},
            )
            return [], scores

        logger.info(
            "Page selector: %d -> %d pages (threshold=%d/10, scores=%s)",
            len(candidate_pages),
            len(selected),
            effective_threshold,
            {idx: round(scores[idx] * 10) for idx in selected},
        )
        return selected, scores

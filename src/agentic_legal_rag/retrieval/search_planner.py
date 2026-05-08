"""LLM-driven search planning: route classification, case/law resolution,
query decomposition, and expansion in a single inference call.

Builds one SearchPlan that the retrieval layer can consume directly.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field

from cerebras.cloud.sdk import Cerebras

from agentic_legal_rag.answering.llm import _get_model, cerebras_call_with_retry
from agentic_legal_rag.retrieval.search import (
    _CASE_NUMBER_RE,
    _LEGAL_CITATION_RE,
    normalize_case_number,
)

logger = logging.getLogger(__name__)

# Law name pattern: "DIFC Law No. 7 of 2018", "DIFC Court Law", etc.
_LAW_NAME_RE = re.compile(
    r"(?:DIFC|Dubai)\s+(?:[\w\s]+?)\s+(?:Law|Regulations?|Rules?)"
    r"(?:\s+No\.?\s*\d+)?"
    r"(?:\s+of\s+\d{4})?",
    re.IGNORECASE,
)


def _strip_case_numbers(text: str) -> str:
    """Remove case number patterns from query text for FTS."""
    return _CASE_NUMBER_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------


@dataclass
class SearchPlan:
    """Output of the search planner — everything retrieval needs."""

    route: str  # case | law | multi_doc | overlap | general
    case_numbers: list[str] = field(default_factory=list)
    law_references: list[str] = field(default_factory=list)
    target_doc_ids: list[str] = field(default_factory=list)
    primary_query: str = ""  # computed by regex, not LLM
    negative_fact: bool = False  # kept for compat, not LLM-generated
    needs_title_pages: bool = False  # derived from route, not LLM
    decomposition: list[str] = field(default_factory=list)  # max 4
    expansion: list[str] = field(default_factory=list)  # max 2
    answerable: str = "normal_corpus_question"  # D: adversarial classification
    question_focus: str = ""  # F: 3-5 word info need for selector
    needs_last_pages: bool = False  # G: inject last page for date/registrar


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_PLANNER_SYSTEM_PROMPT = """\
You are a search planner for a legal document retrieval system over DIFC \
(Dubai International Financial Centre) court documents and laws.

Given a question and its expected answer type, produce a search plan.

## Route classification

Classify the question into exactly one route:
- "case": a single case number appears (e.g. "CFI 057/2025")
- "multi_doc": 2 or more case numbers appear
- "overlap": 2 or more case numbers AND the question asks about shared \
entities across those cases (judge overlap, party overlap, common dates, etc.)
- "law": the question references a specific law by name (e.g. "DIFC Law \
No. 7 of 2018") but no case numbers
- "general": none of the above

## Case and law extraction

Extract all case numbers (e.g. "CFI 057/2025", "SCT 295/2025") and law \
references (e.g. "DIFC Law No. 7 of 2018") verbatim from the question.
- Neutral citations: "[2025] DIFC SCT 042" → extract as "SCT 042/2025"
- Dash format: "CFI-069-2024" → extract as "CFI 069/2024"
- Bundled: "ENF-022-2023; ENF-023-2023; CFI-046-2023" → extract each \
as a separate case number
- Cross-law comparison: if 2+ laws are compared with no cases, route \
as "multi_doc" with both law_references

Law references include:
- Formal law numbers: "DIFC Law No. 7 of 2018", "Federal Law No. 8 \
of 2004"
- Short law names: "Data Protection Law", "Employment Law", \
"Companies Law", "Real Property Law", "Law of Obligations", \
"Electronic Transactions Law"
- Regulations: "Employment Regulations", "Companies Regulations", \
"General Partnership Regulations", "Strata Title Regulations", \
"Security Regulations"
- Consultation papers: "Consultation Paper No. 5 of 2019"
Always extract the FULL name as it appears in the question into \
law_references. Expand common abbreviations: "IP Law" means \
"Intellectual Property Law", "DP Law" means "Data Protection Law". \
Route as "law" (single reference) or "multi_doc" \
(2+ references being compared).

## Answerable classification

Classify the question:
- "normal_corpus_question": any question about DIFC laws, regulations, \
court cases, consultation papers, or any question that references a \
specific document or case number. This includes false-premise questions \
and questions about topics a document doesn't cover — the answer LLM \
will determine answerability from the retrieved evidence.
- "general_knowledge_or_off_topic": clearly outside the DIFC legal \
corpus AND does not reference any specific document or case. \
Examples: "What is the tallest mountain in the world?", "How many \
continents are there?", "Who invented the telephone?"

If in doubt, classify as normal_corpus_question. Only use \
general_knowledge_or_off_topic for questions with zero connection \
to DIFC law, regulations, or court cases.

## Last pages

Set needs_last_pages to true if the question asks about: date of \
issue, registrar signature, filing date, or court order outcome \
("IT IS HEREBY ORDERED"). This information is typically on the last \
page of court documents.

## Question focus

Provide a 3-5 word phrase describing the specific information sought. \
Examples: "date of issue", "presiding judge name", "claim amount", \
"order outcome ruling", "party names".

## Decomposition

For multi-case or multi-entity questions, decompose into per-case \
sub-queries (max 4). These are FTS keyword queries — short and direct.
Examples:
- "Is there a judge in both CFI 057 and SCT 295?" -> \
["judges CFI 057/2025", "judges SCT 295/2025"]
- "Higher monetary claim: X or Y?" -> \
["X monetary claim amount", "Y monetary claim amount"]
- "Was SCT 295/2025 appealed to the CFI?" -> \
["SCT 295/2025 order decision", "appeal SCT 295/2025 CFI"]
- Single-case or single-law questions: leave decomposition empty.

Rules for decomposition queries:
- Keep case numbers in the sub-queries
- Keep article/section references in relevant queries
- Use keywords, not natural language sentences
- Each query: 3-10 words
- Max 4 queries (one per case/entity)
- For appeal chain questions, search for BOTH the original case AND \
any higher-court case referencing it

## Expansion

Produce 1-2 FTS search queries to supplement the main search. \
These are keyword-focused queries used for boosting retrieval results.

First query (REQUIRED): an FTS-optimized rewrite of the question — \
extract the key search terms, keep case numbers and law references, \
drop filler words ("based on", "considering", "looking only at").
Second query (OPTIONAL): a vocabulary variant if the question uses \
terms that may not match the source documents.

Examples:
- "Looking only at the last page of case SCT 514/2025, what was the \
outcome?" -> ["outcome order application SCT 514/2025", \
"IT IS HEREBY ORDERED THAT"]
- "Based on the full case files for DEC 001/2025 and CFI 057/2025, \
was there any judge involved in both cases?" -> \
["judge involved DEC 001/2025 CFI 057/2025", \
"His Honour Judge presiding judicial officer"]
- "Which DIFC Laws were amended by DIFC Law No. 2 of 2022?" -> \
["DIFC Laws amended DIFC Law No. 2 of 2022"]
- "Who administers the Employment Law?" -> \
["administers Employment Law responsible"]

For deictic references ("these Regulations", "the Law") with no document \
name, use article numbers or defined terms from the question as search \
anchors in expansion queries.

Max 2 expansion queries.

## Response format

You MUST respond with a JSON object containing these fields in this order:

1. "analysis": string — brief analysis of the question (what is being \
asked, what entities are mentioned)
2. "answerable": string — one of: normal_corpus_question, \
general_knowledge_or_off_topic
3. "route": string — one of: case, law, multi_doc, overlap, general
4. "case_numbers": array of strings — extracted case numbers
5. "law_references": array of strings — extracted law name references
6. "question_focus": string — 3-5 word description of specific \
information needed
7. "needs_last_pages": boolean — inject last pages for date/registrar info
8. "decomposition": array of strings — per-case sub-queries (max 4)
9. "expansion": array of strings — FTS keyword queries: first is a \
rewrite of the question, second (optional) is a vocabulary variant (max 2)
"""


# ---------------------------------------------------------------------------
# SearchPlanner
# ---------------------------------------------------------------------------


class SearchPlanner:
    """Unified search planner: single LLM call produces route, refs,
    doc-id resolution, decomposition, and expansion."""

    def __init__(
        self,
        api_key: str | None = None,
        case_index: dict[str, list[str]] | None = None,
        db_path: str | None = None,
    ) -> None:
        resolved_key = api_key or os.environ.get("CEREBRAS_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Cerebras API key required. Pass api_key= or set CEREBRAS_API_KEY."
            )
        self._client = Cerebras(api_key=resolved_key)
        self._model = _get_model()
        self._case_index = case_index or {}
        self._db_path = db_path

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self, question_text: str, answer_type: str) -> SearchPlan:
        """Generate a search plan for the question. Single LLM call."""
        user_prompt = (
            f"Question: {question_text}\n"
            f"Answer type: {answer_type}"
        )

        call_start = time.perf_counter()
        try:
            response = cerebras_call_with_retry(
                self._client,
                model=self._model,
                messages=[
                    {"role": "system", "content": _PLANNER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
                max_completion_tokens=2000,
                temperature=0,
                response_format={"type": "json_object"},
            )
        except Exception:
            logger.exception("Search planner API call failed — using regex fallback")
            return self._regex_fallback(question_text)

        duration_ms = int((time.perf_counter() - call_start) * 1000)

        raw_content = response.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            logger.warning(
                "Search planner returned non-JSON: %s — using regex fallback",
                raw_content[:200],
            )
            return self._regex_fallback(question_text)

        # Log analysis for debugging
        analysis = parsed.get("analysis", "")
        if analysis:
            logger.debug("Search planner analysis: %s", str(analysis)[:300])

        plan = self._parse_llm_response(parsed, question_text)

        logger.info(
            "Search planner: %dms, route=%s, cases=%d, laws=%d, "
            "docs=%d, decomp=%d, expand=%d",
            duration_ms,
            plan.route,
            len(plan.case_numbers),
            len(plan.law_references),
            len(plan.target_doc_ids),
            len(plan.decomposition),
            len(plan.expansion),
        )
        logger.debug("Search plan: %s", plan)

        return plan

    # ------------------------------------------------------------------
    # LLM response parsing
    # ------------------------------------------------------------------

    def _parse_llm_response(
        self, parsed: dict, question_text: str
    ) -> SearchPlan:
        """Parse and validate the LLM JSON response into a SearchPlan."""
        # Route
        route = parsed.get("route", "general")
        if route not in ("case", "law", "multi_doc", "overlap", "general"):
            route = "general"

        # Case numbers — validate as list of strings
        case_numbers_raw = parsed.get("case_numbers", [])
        if not isinstance(case_numbers_raw, list):
            case_numbers_raw = []
        case_numbers = [
            normalize_case_number(str(cn))
            for cn in case_numbers_raw
            if isinstance(cn, str) and cn.strip()
        ]

        # Law references — validate as list of strings
        law_refs_raw = parsed.get("law_references", [])
        if not isinstance(law_refs_raw, list):
            law_refs_raw = []
        law_references = [
            str(lr).strip()
            for lr in law_refs_raw
            if isinstance(lr, str) and lr.strip()
        ]

        # Removed fields — compute deterministically
        primary_query = _strip_case_numbers(question_text)
        negative_fact = False
        needs_title_pages = route in ("multi_doc", "overlap")

        # New fields — D: answerable
        _VALID_ANSWERABLE = {
            "normal_corpus_question",
            "general_knowledge_or_off_topic",
        }
        answerable_raw = str(parsed.get("answerable", "normal_corpus_question"))
        answerable = answerable_raw if answerable_raw in _VALID_ANSWERABLE else "normal_corpus_question"

        # F: question_focus
        question_focus = str(parsed.get("question_focus", "")).strip()[:50]

        # G: needs_last_pages
        needs_last_pages = bool(parsed.get("needs_last_pages", False))

        # Decomposition — max 4
        decomp_raw = parsed.get("decomposition", [])
        if not isinstance(decomp_raw, list):
            decomp_raw = []
        decomposition = [
            str(q).strip()
            for q in decomp_raw
            if isinstance(q, str) and q.strip()
        ][:4]

        # Expansion — max 2 (FTS rewrite + optional vocab variant)
        expand_raw = parsed.get("expansion", [])
        if not isinstance(expand_raw, list):
            expand_raw = []
        expansion = [
            str(q).strip()
            for q in expand_raw
            if isinstance(q, str) and q.strip()
        ][:2]

        # Post-LLM resolution: case_numbers -> target_doc_ids
        target_doc_ids = self._resolve_doc_ids(case_numbers, law_references)

        return SearchPlan(
            route=route,
            case_numbers=case_numbers,
            law_references=law_references,
            target_doc_ids=target_doc_ids,
            primary_query=primary_query,
            negative_fact=negative_fact,
            needs_title_pages=needs_title_pages,
            decomposition=decomposition,
            expansion=expansion,
            answerable=answerable,
            question_focus=question_focus,
            needs_last_pages=needs_last_pages,
        )

    # ------------------------------------------------------------------
    # Document ID resolution
    # ------------------------------------------------------------------

    def _resolve_doc_ids(
        self,
        case_numbers: list[str],
        law_references: list[str],
    ) -> list[str]:
        """Resolve case numbers and law references to document IDs."""
        doc_ids: list[str] = []
        seen: set[str] = set()

        # Case numbers -> doc_ids via in-memory case_index
        for cn in case_numbers:
            for doc_id in self._case_index.get(cn, []):
                if doc_id not in seen:
                    seen.add(doc_id)
                    doc_ids.append(doc_id)

        # Law references -> doc_ids via law_title_index DB table
        if law_references and self._db_path:
            try:
                conn = sqlite3.connect(self._db_path)
                try:
                    for law_ref in law_references:
                        normalized = law_ref.strip().lower()
                        if not normalized:
                            continue
                        # Exact match first
                        rows = conn.execute(
                            "SELECT doc_id FROM law_title_index WHERE pattern = ?",
                            (normalized,),
                        ).fetchall()
                        # Fuzzy fallback: substring match on index patterns
                        # Cap per fuzzy tier to avoid over-scoping (e.g. bare
                        # "Consultation Paper" matching 51 docs). Sort by
                        # pattern specificity (closest length to query) first.
                        _MAX_FUZZY_PER_REF = 8
                        if not rows and len(normalized) > 8:
                            # Extract core terms (strip prefixes + parentheticals)
                            core = normalized
                            for prefix in ("difc ", "the ", "dubai "):
                                if core.startswith(prefix):
                                    core = core[len(prefix):]
                            core = re.sub(r"\s*\([^)]*\)\s*", " ", core).strip()

                            # Forward: index pattern contains core
                            fwd = conn.execute(
                                "SELECT DISTINCT doc_id, pattern FROM law_title_index "
                                "WHERE pattern LIKE ?",
                                (f"%{core}%",),
                            ).fetchall()
                            if fwd:
                                fwd.sort(key=lambda r: abs(len(r[1]) - len(normalized)))
                                rows = [(r[0],) for r in fwd[:_MAX_FUZZY_PER_REF]]
                            # Reverse: query contains index pattern
                            if not rows:
                                rev = conn.execute(
                                    "SELECT DISTINCT doc_id, pattern FROM law_title_index "
                                    "WHERE ? LIKE '%' || pattern || '%'",
                                    (normalized,),
                                ).fetchall()
                                if rev:
                                    rev.sort(key=lambda r: abs(len(r[1]) - len(normalized)))
                                    rows = [(r[0],) for r in rev[:_MAX_FUZZY_PER_REF]]
                            # Word-stem fallback: truncate words to 5 chars,
                            # match all stems (handles plural/suffix mismatches
                            # like "security" vs "securities")
                            if not rows:
                                words = [w for w in core.split() if len(w) > 3]
                                if len(words) >= 2:
                                    stems = [w[:5] for w in words[:4]]
                                    where = " AND ".join(
                                        "pattern LIKE ?" for _ in stems
                                    )
                                    params = [f"%{s}%" for s in stems]
                                    stm = conn.execute(
                                        "SELECT DISTINCT doc_id, pattern FROM law_title_index "
                                        f"WHERE {where}",
                                        params,
                                    ).fetchall()
                                    if stm:
                                        stm.sort(key=lambda r: abs(len(r[1]) - len(normalized)))
                                        rows = [(r[0],) for r in stm[:_MAX_FUZZY_PER_REF]]
                            if rows:
                                logger.info(
                                    "Fuzzy law_title match: %r -> %d docs (core=%r)",
                                    law_ref, len(rows), core,
                                )
                        for (doc_id,) in rows:
                            if doc_id not in seen:
                                seen.add(doc_id)
                                doc_ids.append(doc_id)
                finally:
                    conn.close()
            except Exception:
                logger.warning(
                    "Failed to query law_title_index for %s", law_references,
                    exc_info=True,
                )

        return doc_ids

    # ------------------------------------------------------------------
    # Regex fallback
    # ------------------------------------------------------------------

    def _regex_fallback(self, question_text: str) -> SearchPlan:
        """Classify using regexes when the LLM call fails or returns bad JSON."""
        case_matches = _CASE_NUMBER_RE.findall(question_text)
        case_numbers = list(dict.fromkeys(
            normalize_case_number(m) for m in case_matches
        ))

        law_matches = _LAW_NAME_RE.findall(question_text)
        law_references = list(dict.fromkeys(
            lr.strip() for lr in law_matches if lr.strip()
        ))

        if len(case_numbers) >= 2:
            route = "multi_doc"
        elif case_numbers:
            route = "case"
        elif law_references:
            route = "law"
        else:
            route = "general"

        primary_query = _strip_case_numbers(question_text)
        needs_title_pages = route in ("multi_doc", "overlap")
        target_doc_ids = self._resolve_doc_ids(case_numbers, law_references)

        logger.info("Search planner regex fallback: route=%s", route)

        return SearchPlan(
            route=route,
            case_numbers=case_numbers,
            law_references=law_references,
            target_doc_ids=target_doc_ids,
            primary_query=primary_query,
            negative_fact=False,
            needs_title_pages=needs_title_pages,
            decomposition=[],
            expansion=[],
            answerable="normal_corpus_question",
            question_focus="",
            needs_last_pages=False,
        )

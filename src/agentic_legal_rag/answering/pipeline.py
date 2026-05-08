"""Full hot-path answerer: search planner -> hybrid search -> page selector -> LLM.

3 LLM calls: SearchPlanner (~250ms) -> PageSelector (~400ms) -> Answer LLM (~300ms).
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from ..enrichment.client import IsaacusClient
from ..models import AnswerResult, Question
from ..retrieval.search import (
    HybridSearcher,
    SearchResult,
    _CASE_NUMBER_RE,
    _LEGAL_CITATION_RE,
    _diversify_case_docs,
    normalize_case_number,
)
from .extractive import (
    extract_best_number,
    extract_date_value,
    parse_boolean,
    truncate_free_text,
)
from .llm import CerebrasClient
from .page_selector import PageSelector

# Optional — imported at runtime if search_planner is provided
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..retrieval.search_planner import SearchPlanner

logger = logging.getLogger(__name__)
_LEADING_INDEFINITE_ARTICLE_RE = re.compile(r"^(?:a|an)\s+(.+)$", re.IGNORECASE)
_CORPUS_SCAN_RE = re.compile(
    r"^Which\s+laws\s+(?:\w+\s+)*(?:mention|were|are|have|include|contain|specify|provide|refer)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Query routing
# ---------------------------------------------------------------------------

ROUTE_CASE = "case"
ROUTE_LAW = "law"
ROUTE_MULTI_DOC = "multi_doc"
ROUTE_OVERLAP = "overlap"
ROUTE_GENERAL = "general"

_SELECTOR_ACTIVATION = 0  # skip selector when candidate set is this small (LLM handles ≤8 pages fine)

# Selector score threshold matrix: per (route, answer_type), tuned via tune_page_selector.py.
# Pages scoring below threshold (0-10) are cut. Cells not listed use _SELECTOR_SCORE_DEFAULT.
_SELECTOR_SCORE: dict[tuple[str, str], int] = {
    # Tuned cells (N≥5, sweep found optimal threshold)
    (ROUTE_CASE, "boolean"): 3,    (ROUTE_CASE, "date"): 3,
    (ROUTE_CASE, "free_text"): 6,  (ROUTE_CASE, "names"): 4,
    (ROUTE_CASE, "number"): 6,
    (ROUTE_GENERAL, "free_text"): 5,
    (ROUTE_LAW, "boolean"): 9,     (ROUTE_LAW, "date"): 8,
    (ROUTE_LAW, "free_text"): 3,   (ROUTE_LAW, "name"): 7,
    (ROUTE_LAW, "number"): 7,
    (ROUTE_MULTI_DOC, "name"): 3,
    (ROUTE_OVERLAP, "boolean"): 6,
    # Sweep found no benefit (best_t=0) — explicitly skip selector for these
    (ROUTE_MULTI_DOC, "boolean"): 0,  (ROUTE_MULTI_DOC, "free_text"): 0,
    (ROUTE_OVERLAP, "name"): 0,
}
_SELECTOR_SCORE_DEFAULT = 4  # safe default for small cells (N<5) and unseen combos

# K matrix: minimum K per (route, answer_type), tuned via tune_retrieval.py.
# For scoped routes, actual K = max(matrix_value, n_target_docs * _K_PAGES_PER_DOC).
_K_MATRIX: dict[tuple[str, str], int] = {
    # Per-cell values from K matrix sweep (6th run, k_min=3, β=5.0 recall-biased, n=3)
    # n*3 override applies for scoped routes with many target docs
    (ROUTE_CASE, "boolean"): 7,   (ROUTE_CASE, "date"): 5,    (ROUTE_CASE, "number"): 11,
    (ROUTE_CASE, "name"): 3,      (ROUTE_CASE, "names"): 3,   (ROUTE_CASE, "free_text"): 9,
    (ROUTE_LAW, "boolean"): 13,   (ROUTE_LAW, "date"): 13,    (ROUTE_LAW, "number"): 11,
    (ROUTE_LAW, "name"): 7,       (ROUTE_LAW, "free_text"): 19,
    (ROUTE_MULTI_DOC, "boolean"): 3,  (ROUTE_MULTI_DOC, "date"): 3,
    (ROUTE_MULTI_DOC, "name"): 13,    (ROUTE_MULTI_DOC, "names"): 3,  (ROUTE_MULTI_DOC, "free_text"): 15,
    (ROUTE_OVERLAP, "boolean"): 3,    (ROUTE_OVERLAP, "name"): 3,
    (ROUTE_GENERAL, "boolean"): 3,    (ROUTE_GENERAL, "number"): 3,
    (ROUTE_GENERAL, "name"): 9,       (ROUTE_GENERAL, "free_text"): 19,
}
_K_DEFAULT = 14       # fallback for unknown combos
_K_PAGES_PER_DOC = 3  # multiplier: K = max(base, n * this) for scoped routes


def effective_k(
    route: str,
    target_doc_ids: set[str] | None = None,
    answer_type: str = "free_text",
) -> int:
    """Return K from the (route, answer_type) matrix, with n*3 override for scoped routes."""
    base_k = _K_MATRIX.get((route, answer_type), _K_DEFAULT)
    n = len(target_doc_ids) if target_doc_ids else 0
    if n > 0:
        return max(base_k, n * _K_PAGES_PER_DOC)
    return base_k


def classify_route(question_text: str) -> tuple[str, list[str], list[str]]:
    """Classify question into a retrieval route using surface features.

    Returns ``(route, case_numbers, legal_citations)`` where:
    - route is one of ROUTE_CASE, ROUTE_LAW, ROUTE_MULTI_DOC, ROUTE_GENERAL
    - case_numbers is list of normalized case number strings
    - legal_citations is list of matched citation strings
    """
    case_matches = _CASE_NUMBER_RE.findall(question_text)
    case_numbers = list(dict.fromkeys(
        normalize_case_number(m) for m in case_matches
    ))

    citation_matches = _LEGAL_CITATION_RE.findall(question_text)
    legal_citations = list(dict.fromkeys(citation_matches))

    if len(case_numbers) >= 2:
        return ROUTE_MULTI_DOC, case_numbers, legal_citations
    elif case_numbers:
        return ROUTE_CASE, case_numbers, legal_citations
    elif legal_citations:
        return ROUTE_LAW, case_numbers, legal_citations
    else:
        return ROUTE_GENERAL, case_numbers, legal_citations


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------



def _dedup_pages(
    page_refs: list[tuple[str, int]],
) -> list[tuple[str, int]]:
    """Deduplicate ``(doc_id, page_number)`` pairs preserving order."""
    seen: set[tuple[str, int]] = set()
    result: list[tuple[str, int]] = []
    for ref in page_refs:
        if ref not in seen:
            seen.add(ref)
            result.append(ref)
    return result


# ---------------------------------------------------------------------------
# PipelineAnswerer
# ---------------------------------------------------------------------------


class PipelineAnswerer:
    """Full hot-path answerer: planner -> search -> page selector -> LLM."""

    def __init__(
        self,
        searcher: HybridSearcher,
        isaacus_client: IsaacusClient,
        cerebras_client: CerebrasClient | None = None,
        page_selector: PageSelector | None = None,
        search_planner: "SearchPlanner | None" = None,
    ):
        self.searcher = searcher
        self.cerebras = cerebras_client
        self.page_selector = page_selector
        self.search_planner = search_planner
        self._pool = ThreadPoolExecutor(max_workers=2) if search_planner else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(self, question: Question) -> AnswerResult:
        """Main entry point.  Returns :class:`AnswerResult`."""
        try:
            # Step 1: Classify route — use planner if available, else regex
            if self.search_planner is not None:
                # Planner LLM + embed run in parallel via shared pool
                plan_future = self._pool.submit(
                    self.search_planner.plan, question.text, question.answer_type,
                )
                embed_future = self._pool.submit(
                    self.searcher._client.embed_query, question.text,
                )
                plan = plan_future.result()
                query_embedding = embed_future.result()

                route = plan.route
                case_numbers = plan.case_numbers
                plan_doc_ids: set[str] = set(plan.target_doc_ids)
                logger.info(
                    "SearchPlan: route=%s, targets=%d, decomp=%d, expand=%d, answerable=%s",
                    route, len(plan_doc_ids), len(plan.decomposition),
                    len(plan.expansion), plan.answerable,
                )
            else:
                plan = None
                query_embedding = None
                route, case_numbers, _citations = classify_route(question.text)
                plan_doc_ids = set()

            # Step 1a: Adversarial short-circuit
            if plan is not None and plan.answerable == "general_knowledge_or_off_topic":
                logger.info("Short-circuit: general_knowledge — %s", question.question_id[:8])
                return AnswerResult(
                    answer=self._null_value(question.answer_type),
                    citations=[],
                    notes=["adversarial_short_circuit"],
                )
            # Step 1b: Corpus scan override — "Which laws mention/were/are..." needs high K
            is_corpus_scan = bool(_CORPUS_SCAN_RE.match(question.text))
            if is_corpus_scan:
                logger.info("Corpus scan detected — overriding K to 60")

            # Step 2: Hybrid search — adaptive K per route
            search_top_k = 60 if is_corpus_scan else 45
            top_n = 60 if is_corpus_scan else (
                effective_k(route, plan_doc_ids, answer_type=question.answer_type)
                if plan is not None else _K_DEFAULT
            )
            search_scope = plan_doc_ids if plan_doc_ids else None
            search_results = self.searcher.search(
                question.text, top_k=search_top_k, scope_doc_ids=search_scope,
                query_embedding=query_embedding,
            )
            if not search_results:
                return self._null_answer(question)

            # Step 2b: Planner-provided decomposition/expansion boost
            if plan is not None and (plan.decomposition or plan.expansion):
                search_results = self._expand_and_boost_from_plan(
                    search_results, route, plan.decomposition, plan.expansion,
                )

            # Step 2b2: Target doc rescue — law route only
            if plan is not None and route == ROUTE_LAW and plan_doc_ids:
                from agentic_legal_rag.retrieval.search import rescue_target_doc_pages
                search_results = rescue_target_doc_pages(
                    search_results, plan_doc_ids, self.searcher,
                    question.text, query_embedding, top_n,
                )

            # Step 2c: Multi-doc diversity guarantee
            # Use plan_doc_ids (includes law-resolved) if planner, else case-only
            case_doc_ids: set[str] = set()
            if plan_doc_ids:
                case_doc_ids = plan_doc_ids
            elif route == ROUTE_MULTI_DOC and len(case_numbers) >= 2:
                for cn in case_numbers:
                    for doc_id in self.searcher._case_index.get(cn, []):
                        case_doc_ids.add(doc_id)

            if case_doc_ids and route in (ROUTE_MULTI_DOC, ROUTE_OVERLAP):
                search_results = _diversify_case_docs(
                    search_results, case_doc_ids, top_n, min_per_doc=2,
                )

            # Take top-N and dedup
            top_results = search_results[:top_n]
            page_refs = _dedup_pages([(r.doc_id, r.page_number) for r in top_results])

            # Step 2d: Title page injection
            # If planner says needs_title_pages, or multi-case question
            inject_titles = (plan is not None and plan.needs_title_pages) or bool(case_doc_ids)
            if inject_titles and case_doc_ids:
                existing_pages = set(page_refs)
                # Inject p1 always; inject p2 for multi_doc/overlap/law
                # (p2 often has TOC, commencement date, or order details)
                inject_p2 = route in (ROUTE_MULTI_DOC, ROUTE_OVERLAP, ROUTE_LAW)
                for doc_id in case_doc_ids:
                    if (doc_id, 1) not in existing_pages:
                        page_refs.append((doc_id, 1))
                    if inject_p2 and (doc_id, 2) not in existing_pages:
                        page_refs.append((doc_id, 2))
                        logger.info("Registrar page injected: %s:p2", doc_id[:8])

            # Step 2e: Last page injection (date of issue, registrar, court orders)
            if plan is not None and plan.needs_last_pages and case_doc_ids:
                existing_pages = set(page_refs)
                last_pages = self.searcher.get_last_page_numbers(case_doc_ids)
                for doc_id, last_pn in last_pages.items():
                    if (doc_id, last_pn) not in existing_pages:
                        page_refs.append((doc_id, last_pn))
                        logger.info("Last page injected: %s:p%d", doc_id[:8], last_pn)

            # Step 2f: Page selector — per-cell score threshold
            question_focus = plan.question_focus if plan else ""
            page_scores: dict[tuple[str, int], float] = {}
            cached_meta: list[dict] = []
            selector_threshold = _SELECTOR_SCORE.get(
                (route, question.answer_type), _SELECTOR_SCORE_DEFAULT
            )
            if (self.page_selector is not None
                    and selector_threshold > 0
                    and len(page_refs) > _SELECTOR_ACTIVATION):
                page_refs, page_scores, cached_meta = self._apply_page_selector_to_refs(
                    question, page_refs, question_focus=question_focus,
                    route=route,
                    target_doc_ids=list(case_doc_ids) if case_doc_ids else None,
                    threshold=selector_threshold,
                )

            if not page_refs:
                return self._null_answer(question)

            # Step 3: Build evidence — reuse cached metadata from selector
            if cached_meta:
                meta_lookup = {(m["doc_id"], m["page_number"]): m for m in cached_meta}
                evidence_pages = [meta_lookup[ref] for ref in page_refs if ref in meta_lookup]
            else:
                evidence_pages = self.searcher.get_pages_with_meta(page_refs)

            # Attach case number to evidence so LLM can map pages to cases
            if case_numbers:
                doc_to_case: dict[str, str] = {}
                for cn in case_numbers:
                    for did in self.searcher._case_index.get(cn, []):
                        doc_to_case[did] = cn
                for ep in evidence_pages:
                    cn = doc_to_case.get(ep.get("doc_id", ""))
                    if cn:
                        ep["case_number"] = cn

            # Attach selector scores so final LLM sees them
            if page_scores:
                for ep in evidence_pages:
                    key = (ep.get("doc_id", ""), ep.get("page_number", 0))
                    if key in page_scores:
                        ep["score"] = page_scores[key]

            return self._route_answer_from_pages(
                question, page_refs, evidence_pages, route,
            )
        except Exception:
            logger.exception("Pipeline failed for question %s", question.question_id)
            return self._null_answer(question)

    # ------------------------------------------------------------------
    # Query expansion + boost
    # ------------------------------------------------------------------

    _BOOST_WEIGHTS = {
        ROUTE_CASE: (0.5, 0.3),
        ROUTE_MULTI_DOC: (0.5, 0.6),
        ROUTE_OVERLAP: (0.5, 0.6),
        ROUTE_LAW: (0.3, 0.1),
        ROUTE_GENERAL: (0.5, 0.4),
    }

    def _expand_and_boost_from_plan(
        self,
        search_results: list[SearchResult],
        route: str,
        decomposition: list[str],
        expansion: list[str],
    ) -> list[SearchResult]:
        """Apply expansion boost using planner-provided sub-queries (no extra LLM call)."""
        if not search_results:
            return search_results

        all_queries = decomposition + expansion
        if not all_queries:
            return search_results

        expansion_best: dict[tuple[str, int], float] = {}

        # Run sub-queries in parallel via searcher's thread pool
        futures = [
            self.searcher._search_pool.submit(
                self.searcher.search_fts_and_lookups, q, 50)
            for q in all_queries
        ]
        for fut in futures:
            for r in fut.result():
                key = (r.doc_id, r.page_number)
                if key not in expansion_best or r.rrf_score > expansion_best[key]:
                    expansion_best[key] = r.rrf_score

        if not expansion_best:
            return search_results

        existing_boost, novel_boost = self._BOOST_WEIGHTS.get(route, (0.5, 0.3))

        original_keys = {(r.doc_id, r.page_number): i for i, r in enumerate(search_results)}
        boosted = list(search_results)
        for key, exp_score in expansion_best.items():
            if key in original_keys:
                idx = original_keys[key]
                boosted[idx] = SearchResult(
                    doc_id=boosted[idx].doc_id,
                    page_number=boosted[idx].page_number,
                    rrf_score=boosted[idx].rrf_score + exp_score * existing_boost,
                    sources=boosted[idx].sources + ["expansion"],
                )
            else:
                boosted.append(SearchResult(
                    doc_id=key[0], page_number=key[1],
                    rrf_score=exp_score * novel_boost,
                    sources=["expansion"],
                ))
        boosted.sort(key=lambda r: r.rrf_score, reverse=True)
        return boosted

    # ------------------------------------------------------------------
    # LLM-based page selection
    # ------------------------------------------------------------------

    def _apply_page_selector_to_refs(
        self,
        question: Question,
        page_refs: list[tuple[str, int]],
        question_focus: str = "",
        route: str = "",
        target_doc_ids: list[str] | None = None,
        threshold: int | None = None,
    ) -> tuple[list[tuple[str, int]], dict[tuple[str, int], float], list[dict]]:
        """Use the SGR-style page selector to score and filter page_refs.

        Returns (filtered_page_refs, scores_dict, all_pages_meta) where
        scores_dict maps (doc_id, page_number) to relevance score and
        all_pages_meta is the pre-fetched metadata for reuse by the caller.
        Falls back to (all_page_refs, {}, []) if the selector fails.
        """
        if not self.page_selector or not page_refs:
            return page_refs, {}, []

        pages_meta = self.searcher.get_pages_with_meta(page_refs)

        candidate_pages: list[dict] = []
        for i, meta in enumerate(pages_meta, 1):
            candidate_pages.append({
                "index": i,
                "doc_id": meta.get("doc_id", ""),
                "page_number": meta.get("page_number", 0),
                "doc_type": meta.get("doc_type"),
                "title": meta.get("title"),
                "summary": meta.get("retrieval_summary") or meta.get("markdown") or meta.get("plain_text") or "",
            })

        selected_indices, idx_scores = self.page_selector.select_pages(
            question_text=question.text,
            answer_type=question.answer_type,
            candidate_pages=candidate_pages,
            question_focus=question_focus,
            route=route,
            target_doc_ids=target_doc_ids,
            threshold=threshold,
        )

        selected_set = set(selected_indices)
        if not selected_set:
            if idx_scores:
                # Selector scored pages but all below threshold → null answer
                logger.info("Page selector: all pages below threshold — returning empty")
                return [], {}, pages_meta
            # API error (no scores at all) — fall back to all pages
            logger.warning("Page selector returned no scores — using all pages")
            return page_refs, {}, pages_meta

        filtered = [
            ref for i, ref in enumerate(page_refs, 1)
            if i in selected_set
        ]

        if not filtered:
            logger.warning("Page selector indices didn't match page_refs — using all")
            return page_refs, {}, pages_meta

        # Convert index-based scores to (doc_id, page_number)-based scores
        scores_dict: dict[tuple[str, int], float] = {}
        for i, ref in enumerate(page_refs, 1):
            if i in idx_scores:
                scores_dict[ref] = idx_scores[i]

        logger.info("Page selector: %d -> %d pages", len(page_refs), len(filtered))
        return filtered, scores_dict, pages_meta

    # ------------------------------------------------------------------
    # Step 2: Deduplicate to pages
    # ------------------------------------------------------------------

    # Delegate to module-level function
    _dedup_pages = staticmethod(_dedup_pages)

    # ------------------------------------------------------------------
    # Step 3: Answer extraction
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Step 3: Routing — always through LLM
    # ------------------------------------------------------------------

    def _route_answer_from_pages(
        self,
        question: Question,
        page_refs: list[tuple[str, int]],
        evidence_pages: list[dict],
        route: str = ROUTE_GENERAL,
    ) -> AnswerResult:
        """Generate answer via LLM from evidence pages."""
        route_note = f"route={route}"

        gen_result = self._generate_with_llm(question, evidence_pages, route=route)

        if gen_result is not None:
            llm_answer, used_excerpts, answerable, llm_metrics = gen_result

            if answerable is False:
                # Force null for deterministic types when unanswerable.
                # LLM may return false/0/etc but gold expects null.
                unanswerable_answer = self._null_value(question.answer_type)
                return AnswerResult(
                    answer=unanswerable_answer,
                    citations=[],
                    notes=[route_note, "path=llm", "answerable=false"],
                    llm_metrics=llm_metrics,
                )

            citations = self._citations_from_excerpts(used_excerpts, page_refs)
            return AnswerResult(
                answer=llm_answer,
                citations=citations,
                notes=[route_note, "path=llm"],
                llm_metrics=llm_metrics,
            )

        return AnswerResult(
            answer=self._null_value(question.answer_type),
            citations=[],
            notes=[route_note, "path=null"],
        )

    @staticmethod
    def _citations_from_excerpts(
        used_excerpts: list[int] | None,
        evidence_citations: list[tuple[str, int]],
    ) -> list[tuple[str, int]]:
        """Map LLM-reported used_excerpts (1-based) to citation page refs.

        - ``None``: LLM didn't report excerpts → fall back to all evidence citations
        - ``[]``: LLM explicitly used nothing → return empty (unanswerable)
        - ``[1, 3]``: LLM used specific excerpts → map to citations
        """
        if used_excerpts is None or not evidence_citations:
            return evidence_citations
        if len(used_excerpts) == 0:
            return []  # LLM explicitly said it used no excerpts

        # Convert 1-based excerpt indices to 0-based, validate bounds
        selected: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        for idx in used_excerpts:
            i = idx - 1  # 1-based to 0-based
            if 0 <= i < len(evidence_citations):
                ref = evidence_citations[i]
                if ref not in seen:
                    seen.add(ref)
                    selected.append(ref)

        # Fall back to all evidence if LLM returned invalid indices
        return selected if selected else evidence_citations

    # ------------------------------------------------------------------
    # LLM generation
    # ------------------------------------------------------------------

    def _generate_with_llm(
        self,
        question: Question,
        evidence_pages: list[dict],
        route: str = "",
    ) -> tuple | None:
        """Generate an answer using Cerebras LLM with rich context.

        Returns ``(coerced_answer, used_excerpts, answerable, llm_metrics)`` or
        ``None`` on failure. ``used_excerpts`` is a list of 1-based excerpt
        indices the LLM used.
        """
        if not self.cerebras or not evidence_pages:
            return None

        result = self.cerebras.generate_answer(
            question_text=question.text,
            answer_type=question.answer_type,
            evidence_pages=evidence_pages,
            route=route,
        )

        raw_answer = result.get("answer")
        if raw_answer is None:
            return None

        coerced = self._coerce_answer(question.answer_type, raw_answer, question.text)
        used_excerpts = result.get("used_excerpts")  # None = not reported, [] = explicitly empty
        answerable = result.get("answerable")
        llm_metrics = {
            k: result[k]
            for k in ("input_tokens", "output_tokens", "reasoning_tokens", "llm_duration_ms")
            if k in result
        } or None
        return coerced, used_excerpts, answerable, llm_metrics

    @staticmethod
    def _coerce_answer(answer_type: str, raw_answer, question_text: str):
        """Coerce a raw answer (from LLM JSON or extractor text) into the expected type."""
        if answer_type == "boolean":
            if isinstance(raw_answer, bool):
                return raw_answer
            return parse_boolean(str(raw_answer))
        elif answer_type == "number":
            if isinstance(raw_answer, (int, float)):
                return raw_answer
            return extract_best_number(str(raw_answer), question_text)
        elif answer_type == "date":
            return extract_date_value(str(raw_answer)) if raw_answer else None
        elif answer_type == "name":
            if isinstance(raw_answer, dict):
                raw_answer = raw_answer.get("answer")
                if raw_answer is None or isinstance(raw_answer, dict):
                    return None
            value = str(raw_answer).strip()
            if not value:
                return None
            match = _LEADING_INDEFINITE_ARTICLE_RE.match(value)
            if match:
                value = match.group(1).strip()
            return value or None
        elif answer_type == "names":
            if isinstance(raw_answer, list):
                return [str(n).strip() for n in raw_answer if str(n).strip()]
            parts = re.split(r",\s*|\s+and\s+", str(raw_answer))
            return [n.strip() for n in parts if n.strip()] or None
        else:
            return truncate_free_text(str(raw_answer))

    # ------------------------------------------------------------------
    # Null answers
    # ------------------------------------------------------------------

    def _null_answer(self, question: Question) -> AnswerResult:
        """Return appropriate null for the question type."""
        return AnswerResult(
            answer=self._null_value(question.answer_type),
            citations=[],
            notes=["null_answer"],
        )

    @staticmethod
    def _null_value(answer_type: str):
        if answer_type == "free_text":
            return "There is no information on this question in the provided documents."
        return None

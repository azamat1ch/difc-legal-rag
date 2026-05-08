"""Tests for PipelineAnswerer with fully mocked IsaacusClient and HybridSearcher."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from agentic_legal_rag.answering.pipeline import (
    PipelineAnswerer,
    ROUTE_CASE,
    ROUTE_GENERAL,
    ROUTE_LAW,
    ROUTE_MULTI_DOC,
    classify_route,
)
from agentic_legal_rag.models import AnswerResult, Question
from agentic_legal_rag.retrieval.search import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_question(
    qid: str = "q1",
    text: str = "What is the name of the claimant?",
    answer_type: str = "name",
) -> Question:
    return Question(question_id=qid, text=text, answer_type=answer_type)


def _make_search_result(
    doc_id: str = "doc1", page_number: int = 1, rrf_score: float = 0.5
) -> SearchResult:
    return SearchResult(doc_id=doc_id, page_number=page_number, rrf_score=rrf_score)


def _make_page_tuple(
    doc_id: str = "doc1",
    page_number: int = 1,
    plain_text: str = "The claimant is John Smith.",
    markdown: str = "The claimant is **John Smith**.",
) -> tuple[str, int, str, str]:
    return (doc_id, page_number, plain_text, markdown)


def _make_page_meta(
    doc_id: str = "doc1",
    page_number: int = 1,
    plain_text: str = "The claimant is John Smith.",
    markdown: str = "The claimant is **John Smith**.",
    doc_type: str = "decision",
    title: str = "Test Case",
) -> dict:
    return {
        "doc_id": doc_id,
        "page_number": page_number,
        "plain_text": plain_text,
        "markdown": markdown,
        "doc_type": doc_type,
        "title": title,
    }



def _build_answerer(
    search_results: list[SearchResult] | None = None,
    page_texts: list[tuple[str, int, str, str]] | None = None,
    page_meta: list[dict] | None = None,
    cerebras_answer: dict | None = None,
) -> PipelineAnswerer:
    """Build a PipelineAnswerer with mocked searcher, client, and cerebras."""
    searcher = MagicMock()
    client = MagicMock()
    cerebras = MagicMock()

    searcher.search.return_value = search_results or []
    searcher.get_pages_text.return_value = page_texts or []
    searcher.get_pages_with_meta.return_value = page_meta or [
        _make_page_meta(did, pn, pt, md)
        for did, pn, pt, md in (page_texts or [])
    ]

    if cerebras_answer is not None:
        # Default used_excerpts to None (not reported) — [] means "used nothing"
        cerebras_answer.setdefault("used_excerpts", None)
        if cerebras_answer.get("answer") is not None:
            cerebras_answer.setdefault("answerable", True)
        cerebras.generate_answer.return_value = cerebras_answer
    else:
        cerebras.generate_answer.return_value = {"answer": None, "reasoning": "mock", "used_excerpts": None}

    return PipelineAnswerer(
        searcher=searcher,
        isaacus_client=client,
        cerebras_client=cerebras,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------



class TestBlocksToPages(unittest.TestCase):
    """Test PipelineAnswerer._dedup_pages() deduplication."""

    def test_deduplicates_same_page(self):
        pages = PipelineAnswerer._dedup_pages([("doc1", 1), ("doc1", 1), ("doc2", 3)])
        self.assertEqual(pages, [("doc1", 1), ("doc2", 3)])

    def test_preserves_order(self):
        pages = PipelineAnswerer._dedup_pages([("doc3", 5), ("doc1", 1), ("doc2", 2)])
        self.assertEqual(pages, [("doc3", 5), ("doc1", 1), ("doc2", 2)])

    def test_empty_list(self):
        self.assertEqual(PipelineAnswerer._dedup_pages([]), [])



class TestCoerceAnswer(unittest.TestCase):
    """Test PipelineAnswerer._coerce_answer() for each answer type."""

    def test_boolean_true(self):
        result = PipelineAnswerer._coerce_answer("boolean", "Yes.", "")
        self.assertIs(result, True)

    def test_boolean_false(self):
        result = PipelineAnswerer._coerce_answer("boolean", "No.", "")
        self.assertIs(result, False)

    def test_boolean_already_typed(self):
        self.assertIs(PipelineAnswerer._coerce_answer("boolean", True, ""), True)
        self.assertIs(PipelineAnswerer._coerce_answer("boolean", False, ""), False)

    def test_boolean_ambiguous_returns_none(self):
        result = PipelineAnswerer._coerce_answer("boolean", "The clause is not enforceable.", "")
        self.assertIsNone(result)

    def test_number(self):
        result = PipelineAnswerer._coerce_answer("number", "30 days", "How many days?")
        self.assertEqual(result, 30)

    def test_number_already_typed(self):
        self.assertEqual(PipelineAnswerer._coerce_answer("number", 42, ""), 42)

    def test_date(self):
        result = PipelineAnswerer._coerce_answer("date", "2024-01-15", "")
        self.assertEqual(result, "2024-01-15")

    def test_name_single(self):
        result = PipelineAnswerer._coerce_answer("name", "John Smith", "")
        self.assertEqual(result, "John Smith")

    def test_name_strips_indefinite_article(self):
        result = PipelineAnswerer._coerce_answer(
            "name", "a Confirmation Statement", ""
        )
        self.assertEqual(result, "Confirmation Statement")

    def test_names_multiple(self):
        result = PipelineAnswerer._coerce_answer("names", "John Smith and Jane Doe", "")
        self.assertIsInstance(result, list)
        self.assertIn("John Smith", result)

    def test_names_already_list(self):
        result = PipelineAnswerer._coerce_answer("names", ["John Smith", "Jane Doe"], "")
        self.assertEqual(result, ["John Smith", "Jane Doe"])

    def test_names_fallback_to_raw(self):
        result = PipelineAnswerer._coerce_answer("names", "some lowercased text", "")
        self.assertIsInstance(result, list)
        self.assertEqual(result, ["some lowercased text"])


class TestNullAnswer(unittest.TestCase):
    """Test PipelineAnswerer._null_answer() for various types."""

    def setUp(self):
        self.answerer = _build_answerer()

    def test_free_text_null(self):
        q = _make_question(answer_type="free_text")
        result = self.answerer._null_answer(q)
        self.assertIsInstance(result, AnswerResult)
        self.assertIsInstance(result.answer, str)
        self.assertIn("null_answer", result.notes)
        self.assertEqual(result.citations, [])

    def test_deterministic_null(self):
        for answer_type in ("boolean", "number", "date", "name", "names"):
            q = _make_question(answer_type=answer_type)
            result = self.answerer._null_answer(q)
            self.assertIsNone(result.answer, f"Expected None for {answer_type}")
            self.assertIn("null_answer", result.notes)
            self.assertEqual(result.citations, [])


class TestAnswerEndToEnd(unittest.TestCase):
    """End-to-end test of PipelineAnswerer.answer() with fully mocked deps."""

    def test_successful_pipeline_name(self):
        """Full pipeline: search -> rerank -> extract -> LLM for a name question."""
        search_results = [
            _make_search_result("doc1", 1, 0.5),
            _make_search_result("doc2", 3, 0.3),
        ]
        page_texts = [
            _make_page_tuple("doc1", 1, "The claimant is John Smith.", "md1"),
            _make_page_tuple("doc2", 3, "The respondent is Jane Doe.", "md2"),
        ]
        answerer = _build_answerer(
            search_results=search_results,
            page_texts=page_texts,
            cerebras_answer={"answer": "John Smith", "reasoning": "claimant identified"},
        )
        question = _make_question(
            text="What is the name of the claimant?", answer_type="name"
        )

        result = answerer.answer(question)

        self.assertIsInstance(result, AnswerResult)
        self.assertEqual(result.answer, "John Smith")
        self.assertIn("path=llm", result.notes)

    def test_no_search_results_returns_null(self):
        answerer = _build_answerer(search_results=[])
        question = _make_question()

        result = answerer.answer(question)

        self.assertIsNone(result.answer)
        self.assertIn("null_answer", result.notes)

    def test_low_rerank_scores_still_return_results(self):
        """Low rerank scores still pass through — adaptive cutoff keeps floor pages."""
        search_results = [_make_search_result("doc1", 1)]
        page_texts = [
            _make_page_tuple("doc1", 1, "The claimant is John Smith.", "md"),
        ]

        answerer = _build_answerer(
            search_results=search_results,
            page_texts=page_texts,
        )
        question = _make_question(
            text="What is the name of the claimant?", answer_type="name"
        )

        result = answerer.answer(question)

        # Should still return a result (adaptive cutoff keeps floor pages)
        self.assertIsInstance(result, AnswerResult)

    def test_pipeline_exception_returns_null(self):
        answerer = _build_answerer()
        answerer.searcher.search.side_effect = RuntimeError("DB crashed")
        question = _make_question()

        result = answerer.answer(question)

        self.assertIsNone(result.answer)
        self.assertIn("null_answer", result.notes)

    def test_boolean_pipeline(self):
        search_results = [_make_search_result("doc1", 1)]
        page_texts = [
            _make_page_tuple("doc1", 1, "The clause is valid.", "md"),
        ]
        answerer = _build_answerer(
            search_results=search_results,
            page_texts=page_texts,
            cerebras_answer={"answer": True, "reasoning": "text confirms"},
        )
        question = _make_question(
            text="Is the clause valid?", answer_type="boolean"
        )

        result = answerer.answer(question)

        self.assertIsInstance(result, AnswerResult)
        self.assertIs(result.answer, True)

    def test_date_pipeline(self):
        search_results = [_make_search_result("doc1", 1)]
        page_texts = [
            _make_page_tuple("doc1", 1, "The ruling was issued on 2024-03-15.", "md"),
        ]
        answerer = _build_answerer(
            search_results=search_results,
            page_texts=page_texts,
            cerebras_answer={"answer": "2024-03-15", "reasoning": "date found"},
        )
        question = _make_question(text="When was it issued?", answer_type="date")

        result = answerer.answer(question)

        self.assertIsInstance(result, AnswerResult)
        self.assertEqual(result.answer, "2024-03-15")

    def test_number_pipeline(self):
        search_results = [_make_search_result("doc1", 1)]
        page_texts = [
            _make_page_tuple("doc1", 1, "The limitation period is 30 days.", "md"),
        ]
        answerer = _build_answerer(
            search_results=search_results,
            page_texts=page_texts,
            cerebras_answer={"answer": 30, "reasoning": "30 days stated"},
        )
        question = _make_question(
            text="How many days is the limitation period?", answer_type="number"
        )

        result = answerer.answer(question)

        self.assertIsInstance(result, AnswerResult)
        self.assertEqual(result.answer, 30)



class TestClassifyRoute(unittest.TestCase):
    """Test classify_route() for surface-feature-based routing."""

    def test_case_route(self):
        route, cases, _cites = classify_route("What was decided in CFI 057/2025?")
        self.assertEqual(route, ROUTE_CASE)
        self.assertEqual(cases, ["CFI 057/2025"])

    def test_multi_doc_route(self):
        route, cases, _cites = classify_route(
            "Compare CFI 057/2025 and SCT 295/2025"
        )
        self.assertEqual(route, ROUTE_MULTI_DOC)
        self.assertEqual(len(cases), 2)

    def test_law_route(self):
        route, _cases, cites = classify_route(
            "What does Article 8(1) say about liability?"
        )
        self.assertEqual(route, ROUTE_LAW)
        self.assertGreater(len(cites), 0)

    def test_general_route(self):
        route, cases, cites = classify_route("What is the limitation period?")
        self.assertEqual(route, ROUTE_GENERAL)
        self.assertEqual(cases, [])
        self.assertEqual(cites, [])

    def test_case_with_citation_is_case(self):
        """Case route takes priority when both case number and citation present."""
        route, cases, cites = classify_route(
            "Under Article 8, what did CFI 057/2025 decide?"
        )
        self.assertEqual(route, ROUTE_CASE)
        self.assertEqual(len(cases), 1)
        self.assertGreater(len(cites), 0)

    def test_deduplicates_case_numbers(self):
        route, cases, _cites = classify_route(
            "In CFI 057/2025, the claimant in CFI 057/2025 argued..."
        )
        self.assertEqual(route, ROUTE_CASE)
        self.assertEqual(cases, ["CFI 057/2025"])



class TestNullCitations(unittest.TestCase):
    """Test that null or unanswerable answers get empty citations."""

    def _make_page_meta_list(self):
        return [_make_page_meta("doc1", 1)]

    def test_null_answer_empty_citations(self):
        answerer = _build_answerer(
            page_texts=[_make_page_tuple()],
            cerebras_answer={"answer": None, "reasoning": "cannot determine"},
        )
        question = _make_question(answer_type="name")
        page_refs = [("doc1", 1)]
        evidence_pages = self._make_page_meta_list()
        result = answerer._route_answer_from_pages(question, page_refs, evidence_pages)
        self.assertEqual(result.citations, [])

    def test_refusal_free_text_empty_citations(self):
        answerer = _build_answerer(
            page_texts=[_make_page_tuple()],
            cerebras_answer={
                "answer": "The information is not available in the provided documents.",
                "reasoning": "not found",
                "answerable": False,
            },
        )
        question = _make_question(answer_type="free_text")
        page_refs = [("doc1", 1)]
        evidence_pages = self._make_page_meta_list()
        result = answerer._route_answer_from_pages(question, page_refs, evidence_pages)
        self.assertEqual(result.citations, [])

    def test_valid_answer_has_citations(self):
        answerer = _build_answerer(
            page_texts=[_make_page_tuple()],
            cerebras_answer={"answer": "John Smith", "reasoning": "found"},
        )
        question = _make_question(answer_type="name")
        page_refs = [("doc1", 1)]
        evidence_pages = self._make_page_meta_list()
        result = answerer._route_answer_from_pages(question, page_refs, evidence_pages)
        self.assertGreater(len(result.citations), 0)

    def test_answerable_explanation_keeps_citations(self):
        answerer = _build_answerer(
            page_texts=[_make_page_tuple()],
            cerebras_answer={
                "answer": "The date is not stated. Section 4 says the Law is enacted on the date specified in the Enactment Notice.",
                "reasoning": "page explains the mechanism",
                "answerable": True,
                "used_excerpts": [1],
            },
        )
        question = _make_question(answer_type="free_text")
        page_refs = [("doc1", 1)]
        evidence_pages = self._make_page_meta_list()
        result = answerer._route_answer_from_pages(question, page_refs, evidence_pages)
        self.assertEqual(result.citations, [("doc1", 1)])


class TestCitationsFromExcerpts(unittest.TestCase):
    """Test PipelineAnswerer._citations_from_excerpts()."""

    def test_maps_used_excerpts_to_citations(self):
        evidence = [("doc1", 1), ("doc2", 3), ("doc3", 5)]
        result = PipelineAnswerer._citations_from_excerpts([1, 3], evidence)
        self.assertEqual(result, [("doc1", 1), ("doc3", 5)])

    def test_empty_excerpts_returns_empty(self):
        """LLM explicitly returned [] — used no excerpts (unanswerable)."""
        evidence = [("doc1", 1), ("doc2", 3)]
        result = PipelineAnswerer._citations_from_excerpts([], evidence)
        self.assertEqual(result, [])

    def test_none_excerpts_returns_all(self):
        """LLM didn't report used_excerpts — fall back to all."""
        evidence = [("doc1", 1), ("doc2", 3)]
        result = PipelineAnswerer._citations_from_excerpts(None, evidence)
        self.assertEqual(result, evidence)

    def test_invalid_indices_fallback_to_all(self):
        evidence = [("doc1", 1), ("doc2", 3)]
        result = PipelineAnswerer._citations_from_excerpts([99], evidence)
        self.assertEqual(result, evidence)

    def test_deduplicates(self):
        evidence = [("doc1", 1), ("doc2", 3)]
        result = PipelineAnswerer._citations_from_excerpts([1, 1, 1], evidence)
        self.assertEqual(result, [("doc1", 1)])

    def test_llm_reports_used_pages_in_pipeline(self):
        """End-to-end: LLM reports used_excerpts → citations reflect only those pages."""
        search_results = [
            _make_search_result("doc1", 1, 0.5),
            _make_search_result("doc2", 3, 0.3),
            _make_search_result("doc3", 5, 0.2),
        ]
        page_texts = [
            _make_page_tuple("doc1", 1, "Page 1.", "md1"),
            _make_page_tuple("doc2", 3, "Page 2.", "md2"),
            _make_page_tuple("doc3", 5, "Page 3.", "md3"),
        ]
        answerer = _build_answerer(
            search_results=search_results,
            page_texts=page_texts,
            cerebras_answer={
                "answer": "John Smith",
                "reasoning": "found in excerpt 1",
                "used_excerpts": [1],
            },
        )
        question = _make_question(answer_type="name")
        result = answerer.answer(question)

        self.assertEqual(result.answer, "John Smith")
        # Only page from excerpt 1 should be cited
        self.assertEqual(result.citations, [("doc1", 1)])


class TestSearchPlanner(unittest.TestCase):
    """Test SearchPlanner routing, resolution, and fallback."""

    def _make_planner(self, case_index=None, llm_response=None):
        from unittest.mock import patch as _patch
        from agentic_legal_rag.retrieval.search_planner import SearchPlanner

        with _patch("agentic_legal_rag.retrieval.search_planner.Cerebras"):
            planner = SearchPlanner(
                api_key="fake-key",
                case_index=case_index or {},
            )

        if llm_response is not None:
            import json
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = json.dumps(llm_response)
            planner._client.chat.completions.create.return_value = mock_response

        return planner

    def test_overlap_routing(self):
        """Two case numbers + overlap question → overlap route."""
        planner = self._make_planner(
            case_index={
                "CFI 057/2025": ["doc_a"],
                "SCT 295/2025": ["doc_b"],
            },
            llm_response={
                "analysis": "comparing judges across two cases",
                "route": "overlap",
                "case_numbers": ["CFI 057/2025", "SCT 295/2025"],
                "law_references": [],
                "primary_query": "is there any judge involved in both cases",
                "negative_fact": False,
                "needs_title_pages": True,
                "decomposition": ["judges CFI 057/2025", "judges SCT 295/2025"],
                "expansion": [],
            },
        )
        plan = planner.plan("Was there a judge in both CFI 057/2025 and SCT 295/2025?", "boolean")
        self.assertEqual(plan.route, "overlap")
        self.assertTrue(plan.needs_title_pages)
        self.assertEqual(len(plan.target_doc_ids), 2)
        self.assertIn("doc_a", plan.target_doc_ids)
        self.assertIn("doc_b", plan.target_doc_ids)

    def test_named_law_resolution(self):
        """Law reference resolves via law_title_index DB lookup."""
        import sqlite3, tempfile, os
        db_path = os.path.join(tempfile.mkdtemp(), "test.db")
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE law_title_index (pattern TEXT, doc_id TEXT)")
        conn.execute("INSERT INTO law_title_index VALUES ('difc law no. 7 of 2018', 'law_doc_7')")
        conn.commit()
        conn.close()

        planner = self._make_planner(
            llm_response={
                "analysis": "asking about a named law",
                "route": "law",
                "case_numbers": [],
                "law_references": ["DIFC Law No. 7 of 2018"],
                "primary_query": "does the law deal with insolvency",
                "negative_fact": True,
                "needs_title_pages": False,
                "decomposition": [],
                "expansion": [],
            },
        )
        planner._db_path = db_path

        plan = planner.plan("Does DIFC Law No. 7 of 2018 deal with insolvency?", "boolean")
        self.assertEqual(plan.route, "law")
        self.assertIn("law_doc_7", plan.target_doc_ids)
        self.assertFalse(plan.negative_fact)

    def test_regex_fallback_on_llm_failure(self):
        """When LLM fails, falls back to regex routing."""
        planner = self._make_planner(
            case_index={"CFI 057/2025": ["doc_cfi"]},
        )
        planner._client.chat.completions.create.side_effect = RuntimeError("API down")

        plan = planner.plan("What is the outcome of CFI 057/2025?", "free_text")
        self.assertEqual(plan.route, "case")
        self.assertEqual(plan.case_numbers, ["CFI 057/2025"])
        self.assertIn("doc_cfi", plan.target_doc_ids)
        self.assertEqual(plan.decomposition, [])  # no decomposition from regex

    def test_regex_fallback_multi_doc(self):
        """Regex fallback with 2+ case numbers → multi_doc."""
        planner = self._make_planner(
            case_index={
                "CFI 057/2025": ["doc1"],
                "SCT 295/2025": ["doc2"],
            },
        )
        planner._client.chat.completions.create.side_effect = RuntimeError("fail")

        plan = planner.plan("Compare CFI 057/2025 and SCT 295/2025 judges", "boolean")
        self.assertEqual(plan.route, "multi_doc")
        self.assertEqual(len(plan.target_doc_ids), 2)


if __name__ == "__main__":
    unittest.main()

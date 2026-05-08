"""Tests for PageSelector and its pipeline integration."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from agentic_legal_rag.answering.page_selector import (
    PageSelector,
    _build_selector_user_prompt,
)
from agentic_legal_rag.answering.pipeline import (
    PipelineAnswerer,
)
from agentic_legal_rag.models import AnswerResult, Question
from agentic_legal_rag.retrieval.search import SearchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_question(
    qid: str = "q1",
    text: str = "What is the Date of Issue?",
    answer_type: str = "date",
) -> Question:
    return Question(question_id=qid, text=text, answer_type=answer_type)


def _make_search_result(
    doc_id: str = "doc1", page_number: int = 1, rrf_score: float = 0.5,
) -> SearchResult:
    return SearchResult(doc_id=doc_id, page_number=page_number, rrf_score=rrf_score)


def _make_page_tuple(
    doc_id: str = "doc1",
    page_number: int = 1,
    plain_text: str = "The Date of Issue is 2026-02-02.",
    markdown: str = "The **Date of Issue** is 2026-02-02.",
) -> tuple[str, int, str, str]:
    return (doc_id, page_number, plain_text, markdown)


def _make_page_meta(
    doc_id: str = "doc1",
    page_number: int = 1,
    plain_text: str = "The Date of Issue is 2026-02-02.",
    markdown: str = "The **Date of Issue** is 2026-02-02.",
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


def _make_candidate_pages() -> list[dict]:
    return [
        {
            "index": 1,
            "doc_id": "doc1",
            "page_number": 1,
            "doc_type": "decision",
            "title": "Smith v Jones",
            "summary": "IN THE DIFC COURTS\nSmith v Jones\nCase No: CFI 001/2025",
        },
        {
            "index": 2,
            "doc_id": "doc1",
            "page_number": 2,
            "doc_type": "decision",
            "title": "Smith v Jones",
            "summary": "Date of Issue: 2 February 2026\nRegistrar signature block...",
        },
        {
            "index": 3,
            "doc_id": "doc2",
            "page_number": 1,
            "doc_type": "law",
            "title": "Employment Law 2019",
            "summary": "Article 1: Definitions...",
        },
    ]


# ---------------------------------------------------------------------------
# Tests: Prompt building
# ---------------------------------------------------------------------------


class TestBuildSelectorPrompt(unittest.TestCase):
    """Test _build_selector_user_prompt formatting."""

    def test_includes_question_and_type(self):
        prompt = _build_selector_user_prompt(
            "What is the Date of Issue?", "date", _make_candidate_pages(),
        )
        self.assertIn("What is the Date of Issue?", prompt)
        self.assertIn("Expected answer type: date", prompt)

    def test_includes_all_candidate_pages(self):
        candidates = _make_candidate_pages()
        prompt = _build_selector_user_prompt("test", "name", candidates)
        self.assertIn("[Page 1:", prompt)
        self.assertIn("[Page 2:", prompt)
        self.assertIn("[Page 3:", prompt)

    def test_includes_doc_type_and_title(self):
        candidates = _make_candidate_pages()
        prompt = _build_selector_user_prompt("test", "name", candidates)
        self.assertIn("decision", prompt)
        self.assertIn('"Smith v Jones"', prompt)

    def test_truncates_doc_id(self):
        candidates = [
            {
                "index": 1,
                "doc_id": "very-long-document-id-that-should-be-truncated",
                "page_number": 1,
                "doc_type": "decision",
                "title": "",
                "summary": "text",
            }
        ]
        prompt = _build_selector_user_prompt("test", "name", candidates)
        self.assertIn("be-truncated", prompt)
        self.assertNotIn("very-long-document-id-that-should-be-truncated", prompt)


# ---------------------------------------------------------------------------
# Tests: PageSelector with mocked Cerebras API
# ---------------------------------------------------------------------------


class TestPageSelector(unittest.TestCase):
    """Test PageSelector.select_pages() with mocked API."""

    def _make_selector(self, response_json: dict, threshold: int = 5) -> PageSelector:
        """Build a PageSelector with mocked Cerebras client."""
        with patch("agentic_legal_rag.answering.page_selector.Cerebras") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            import json

            mock_usage = MagicMock()
            mock_usage.prompt_tokens = 100
            mock_usage.completion_tokens = 50
            mock_usage.completion_tokens_details = None

            mock_choice = MagicMock()
            mock_choice.message.content = json.dumps(response_json)

            mock_response = MagicMock()
            mock_response.usage = mock_usage
            mock_response.choices = [mock_choice]

            mock_client.chat.completions.create.return_value = mock_response

            selector = PageSelector(api_key="test-key")
            selector._threshold = threshold
            return selector

    def test_selects_high_scoring_pages(self):
        selector = self._make_selector({
            "reasoning": "Page 2 has the registrar date block",
            "scores": [
                {"page": 1, "score": 2},
                {"page": 2, "score": 9},
                {"page": 3, "score": 1},
            ],
        })
        indices, scores = selector.select_pages(
            "What is the Date of Issue?", "date", _make_candidate_pages(),
        )
        self.assertEqual(indices, [2])
        self.assertAlmostEqual(scores[2], 0.9)

    def test_multiple_pages_above_threshold(self):
        selector = self._make_selector({
            "reasoning": "Page 1 has caption with party names, page 3 has law ref",
            "scores": [
                {"page": 1, "score": 8},
                {"page": 2, "score": 3},
                {"page": 3, "score": 6},
            ],
        })
        indices, scores = selector.select_pages(
            "Who is the claimant?", "name", _make_candidate_pages(),
        )
        # Sorted by score descending
        self.assertEqual(indices, [1, 3])
        self.assertAlmostEqual(scores[1], 0.8)
        self.assertAlmostEqual(scores[3], 0.6)

    def test_invalid_indices_filtered(self):
        selector = self._make_selector({
            "reasoning": "test",
            "scores": [
                {"page": 1, "score": 7},
                {"page": 99, "score": 9},
                {"page": 2, "score": 6},
            ],
        })
        indices, scores = selector.select_pages(
            "test", "name", _make_candidate_pages(),
        )
        self.assertEqual(indices, [1, 2])
        self.assertNotIn(99, scores)

    def test_empty_candidates_returns_empty(self):
        selector = self._make_selector({})
        indices, scores = selector.select_pages("test", "name", [])
        self.assertEqual(indices, [])
        self.assertEqual(scores, {})

    def test_all_below_threshold_returns_empty(self):
        selector = self._make_selector({
            "reasoning": "nothing relevant",
            "scores": [
                {"page": 1, "score": 2},
                {"page": 2, "score": 3},
                {"page": 3, "score": 1},
            ],
        })
        indices, scores = selector.select_pages(
            "test", "name", _make_candidate_pages(),
        )
        self.assertEqual(indices, [])
        self.assertEqual(len(scores), 3)

    def test_custom_threshold(self):
        selector = self._make_selector({
            "reasoning": "test",
            "scores": [
                {"page": 1, "score": 4},
                {"page": 2, "score": 7},
            ],
        }, threshold=3)
        indices, scores = selector.select_pages(
            "test", "name", _make_candidate_pages(),
        )
        # Both above 3/10 threshold
        self.assertEqual(indices, [2, 1])

    def test_api_failure_fallback(self):
        with patch("agentic_legal_rag.answering.page_selector.Cerebras") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = RuntimeError("API down")

            selector = PageSelector(api_key="test-key")
            indices, scores = selector.select_pages(
                "test", "name", _make_candidate_pages(),
            )
            self.assertEqual(indices, [1, 2, 3])
            self.assertEqual(scores, {})

    def test_non_json_response_fallback(self):
        with patch("agentic_legal_rag.answering.page_selector.Cerebras") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client

            mock_usage = MagicMock()
            mock_usage.prompt_tokens = 50
            mock_usage.completion_tokens = 10
            mock_usage.completion_tokens_details = None

            mock_choice = MagicMock()
            mock_choice.message.content = "not valid json at all"

            mock_response = MagicMock()
            mock_response.usage = mock_usage
            mock_response.choices = [mock_choice]

            mock_client.chat.completions.create.return_value = mock_response

            selector = PageSelector(api_key="test-key")
            indices, scores = selector.select_pages(
                "test", "name", _make_candidate_pages(),
            )
            self.assertEqual(indices, [1, 2, 3])
            self.assertEqual(scores, {})


# ---------------------------------------------------------------------------
# Tests: Pipeline integration
# ---------------------------------------------------------------------------


class TestPipelineWithPageSelector(unittest.TestCase):
    """Test PipelineAnswerer with page_selector enabled."""

    def _build_answerer_with_selector(
        self,
        search_results: list[SearchResult] | None = None,
        page_texts: list[tuple[str, int, str, str]] | None = None,
        page_meta: list[dict] | None = None,
        cerebras_answer: dict | None = None,
        selector_result: list[int] | None = None,
    ) -> PipelineAnswerer:
        searcher = MagicMock()
        client = MagicMock()
        cerebras = MagicMock()
        page_selector = MagicMock()

        searcher.search.return_value = search_results or []
        searcher.get_pages_text.return_value = page_texts or []
        searcher.get_pages_with_meta.return_value = page_meta or [
            _make_page_meta(did, pn, pt, md)
            for did, pn, pt, md in (page_texts or [])
        ]

        if cerebras_answer is not None:
            cerebras_answer.setdefault("used_excerpts", None)
            cerebras.generate_answer.return_value = cerebras_answer
        else:
            cerebras.generate_answer.return_value = {
                "answer": None, "reasoning": "mock", "used_excerpts": None,
            }

        page_selector.select_pages.return_value = selector_result or ([1], {1: 0.9})

        return PipelineAnswerer(
            searcher=searcher,
            isaacus_client=client,
            cerebras_client=cerebras,
            page_selector=page_selector,
        )

    def test_page_selector_filters_pages(self):
        """Page selector picks page 2, pipeline only passes page 2 to LLM."""
        search_results = [
            _make_search_result("doc1", 1, 0.5),
            _make_search_result("doc1", 2, 0.4),
        ]
        page_texts = [
            _make_page_tuple("doc1", 1, "Cover page", "Cover md"),
            _make_page_tuple("doc1", 2, "Date of Issue: 2026-02-02", "Date md"),
        ]
        answerer = self._build_answerer_with_selector(
            search_results=search_results,
            page_texts=page_texts,
            cerebras_answer={
                "answer": "2026-02-02",
                "reasoning": "Date of Issue found",
                "used_excerpts": [1],
            },
            selector_result=([2], {2: 0.9}),
        )

        question = _make_question()
        result = answerer.answer(question)

        self.assertEqual(result.answer, "2026-02-02")
        answerer.page_selector.select_pages.assert_called_once()

    def test_no_selector_uses_rrf_top_n(self):
        """Without page_selector, pipeline uses RRF top-N results."""
        searcher = MagicMock()
        client = MagicMock()
        cerebras = MagicMock()

        search_results = [_make_search_result("doc1", 1, 0.5)]
        page_texts = [_make_page_tuple("doc1", 1)]

        searcher.search.return_value = search_results
        searcher.get_pages_text.return_value = page_texts
        searcher.get_pages_with_meta.return_value = [
            _make_page_meta("doc1", 1),
        ]
        cerebras.generate_answer.return_value = {
            "answer": "John Smith",
            "reasoning": "found",
            "used_excerpts": [1],
        }

        answerer = PipelineAnswerer(
            searcher=searcher,
            isaacus_client=client,
            cerebras_client=cerebras,
            page_selector=None,
        )

        question = Question(
            question_id="q1", text="Who is the claimant?", answer_type="name",
        )
        result = answerer.answer(question)

        self.assertEqual(result.answer, "John Smith")


if __name__ == "__main__":
    unittest.main()

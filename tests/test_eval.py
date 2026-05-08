from __future__ import annotations

import unittest

from agentic_legal_rag.eval.types import (
    EvalReport,
    GoldRow,
    PageRef,
    QuestionScore,
    SubmissionRow,
)
from agentic_legal_rag.eval.scorer import (
    check_contract,
    score_answer,
    score_grounding,
    score_submission,
)
from agentic_legal_rag.eval.slices import (
    answer_slice,
    challenger_slice,
    contract_slice,
    retrieval_slice,
)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def make_gold(
    question_id: str = "q1",
    answer_type: str = "boolean",
    gold_answer: object = True,
    bucket: str = "law_and_document_extraction",
    answerability: str = "answerable",
    gold_primary_pages: tuple[PageRef, ...] = (),
    gold_support_pages: tuple[PageRef, ...] = (),
) -> GoldRow:
    return GoldRow(
        question_id=question_id,
        answer_type=answer_type,
        gold_answer=gold_answer,
        bucket=bucket,
        answerability=answerability,
        gold_primary_pages=gold_primary_pages,
        gold_support_pages=gold_support_pages,
    )


def make_submission(
    question_id: str = "q1",
    answer: object = True,
    retrieved_pages: tuple[PageRef, ...] = (),
) -> SubmissionRow:
    return SubmissionRow(
        question_id=question_id,
        answer=answer,
        retrieved_pages=retrieved_pages,
    )


# ---------------------------------------------------------------------------
# Answer scoring
# ---------------------------------------------------------------------------


class TestScoreAnswer(unittest.TestCase):
    """Unit tests for score_answer(answer_type, gold, pred) -> (correct, tag)."""

    # -- booleans --

    def test_boolean_exact_match(self) -> None:
        correct, tag = score_answer("boolean", True, True)
        self.assertTrue(correct)
        self.assertEqual(tag, "exact_match")

    def test_boolean_mismatch(self) -> None:
        correct, _ = score_answer("boolean", True, False)
        self.assertFalse(correct)

    def test_boolean_null_match(self) -> None:
        correct, tag = score_answer("boolean", None, None)
        self.assertTrue(correct)
        self.assertEqual(tag, "null_match")

    def test_boolean_null_vs_value(self) -> None:
        correct, _ = score_answer("boolean", True, None)
        self.assertFalse(correct)

    # -- numbers --

    def test_number_exact(self) -> None:
        correct, _ = score_answer("number", 7, 7)
        self.assertTrue(correct)

    def test_number_within_one_percent_tolerance(self) -> None:
        correct, _ = score_answer("number", 100, 99.5)
        self.assertTrue(correct)

    def test_number_outside_tolerance(self) -> None:
        correct, _ = score_answer("number", 100, 98)
        self.assertFalse(correct)

    def test_number_zero_exact(self) -> None:
        correct, _ = score_answer("number", 0, 0)
        self.assertTrue(correct)

    def test_number_zero_vs_nonzero(self) -> None:
        correct, _ = score_answer("number", 0, 1)
        self.assertFalse(correct)

    def test_number_null_match(self) -> None:
        correct, tag = score_answer("number", None, None)
        self.assertTrue(correct)
        self.assertEqual(tag, "null_match")

    # -- dates --

    def test_date_exact(self) -> None:
        correct, _ = score_answer("date", "2025-01-15", "2025-01-15")
        self.assertTrue(correct)

    def test_date_mismatch(self) -> None:
        correct, _ = score_answer("date", "2025-01-15", "2025-02-20")
        self.assertFalse(correct)

    # -- name (singular) --

    def test_name_case_insensitive(self) -> None:
        correct, _ = score_answer("name", "SCT 295/2025", "sct 295/2025")
        self.assertTrue(correct)

    def test_name_whitespace_normalization(self) -> None:
        correct, _ = score_answer("name", " Onora ", "Onora")
        self.assertTrue(correct)

    # -- names (list) --

    def test_names_order_independent(self) -> None:
        correct, _ = score_answer("names", ["A", "B"], ["B", "A"])
        self.assertTrue(correct)

    def test_names_case_insensitive(self) -> None:
        correct, _ = score_answer("names", ["Olexa"], ["olexa"])
        self.assertTrue(correct)

    def test_names_partial_mismatch(self) -> None:
        correct, _ = score_answer("names", ["A", "B"], ["A", "C"])
        self.assertFalse(correct)

    # -- free_text --

    def test_free_text_always_skipped(self) -> None:
        correct, tag = score_answer("free_text", "some text", "other text")
        self.assertFalse(correct)
        self.assertEqual(tag, "skipped_free_text")

    def test_free_text_skipped_even_when_identical(self) -> None:
        correct, tag = score_answer("free_text", "same", "same")
        self.assertFalse(correct)
        self.assertEqual(tag, "skipped_free_text")


# ---------------------------------------------------------------------------
# Grounding scoring
# ---------------------------------------------------------------------------


class TestScoreGrounding(unittest.TestCase):
    """Unit tests for score_grounding(gold_pages, pred_pages) -> (precision, recall, f_beta)."""

    def test_both_empty(self) -> None:
        p, r, f = score_grounding((), ())
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(f, 1.0)

    def test_gold_empty_pred_nonempty(self) -> None:
        pred = (PageRef(doc_id="d1", page_numbers=(1,)),)
        p, r, f = score_grounding((), pred)
        self.assertAlmostEqual(p, 0.0)
        self.assertAlmostEqual(r, 0.0)
        self.assertAlmostEqual(f, 0.0)

    def test_gold_nonempty_pred_empty(self) -> None:
        gold = (PageRef(doc_id="d1", page_numbers=(1,)),)
        p, r, f = score_grounding(gold, ())
        self.assertAlmostEqual(p, 0.0)
        self.assertAlmostEqual(r, 0.0)
        self.assertAlmostEqual(f, 0.0)

    def test_perfect_match(self) -> None:
        pages = (PageRef(doc_id="d1", page_numbers=(1, 2)),)
        p, r, f = score_grounding(pages, pages)
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(f, 1.0)

    def test_partial_recall(self) -> None:
        gold = (PageRef(doc_id="d1", page_numbers=(1, 2, 3)),)
        pred = (PageRef(doc_id="d1", page_numbers=(1,)),)
        p, r, f = score_grounding(gold, pred)
        self.assertAlmostEqual(p, 1.0)
        self.assertLess(r, 1.0)

    def test_over_citation(self) -> None:
        gold = (PageRef(doc_id="d1", page_numbers=(1,)),)
        pred = (PageRef(doc_id="d1", page_numbers=(1, 2, 3)),)
        p, r, f = score_grounding(gold, pred)
        self.assertLess(p, 1.0)
        self.assertAlmostEqual(r, 1.0)

    def test_f_beta_weights_recall_heavily(self) -> None:
        """With beta=2.5, recall matters much more than precision.

        Over-citing (high recall, low precision) should score higher than
        under-citing (low recall, high precision) at f_beta level.
        """
        gold = (PageRef(doc_id="d1", page_numbers=(1, 2, 3)),)

        # Over-cite: predicted superset -> p < 1, r = 1
        pred_over = (PageRef(doc_id="d1", page_numbers=(1, 2, 3, 4, 5)),)
        _, _, f_over = score_grounding(gold, pred_over)

        # Under-cite: predicted subset -> p = 1, r < 1
        pred_under = (PageRef(doc_id="d1", page_numbers=(1,)),)
        _, _, f_under = score_grounding(gold, pred_under)

        self.assertGreater(f_over, f_under)


# ---------------------------------------------------------------------------
# Slices
# ---------------------------------------------------------------------------


class TestSlices(unittest.TestCase):
    """Tests for slice helpers that filter GoldRow lists."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = [
            # 6 answer_types, various buckets and answerability
            make_gold(question_id="q-bool", answer_type="boolean", gold_answer=True,
                      bucket="law_and_document_extraction", answerability="answerable"),
            make_gold(question_id="q-date", answer_type="date", gold_answer="2025-01-15",
                      bucket="case_party_extraction", answerability="answerable"),
            make_gold(question_id="q-num", answer_type="number", gold_answer=7,
                      bucket="case_comparisons", answerability="answerable"),
            make_gold(question_id="q-name", answer_type="name", gold_answer="OLEXA",
                      bucket="cross_case_overlap", answerability="answerable"),
            make_gold(question_id="q-names", answer_type="names", gold_answer=["A", "B"],
                      bucket="case_outcome_summaries", answerability="answerable"),
            make_gold(question_id="q-free", answer_type="free_text", gold_answer="Some text",
                      bucket="law_and_document_extraction", answerability="answerable"),
            # unanswerable row
            make_gold(question_id="q-unans", answer_type="boolean", gold_answer=None,
                      bucket="adversarial_or_unanswerable", answerability="unanswerable"),
            # adversarial row
            make_gold(question_id="q-adv", answer_type="boolean", gold_answer=None,
                      bucket="adversarial_or_unanswerable", answerability="adversarial"),
            # ambiguous row
            make_gold(question_id="q-amb", answer_type="number", gold_answer=None,
                      bucket="adversarial_or_unanswerable", answerability="ambiguous"),
            # extra answerable row for variety
            make_gold(question_id="q-bool2", answer_type="boolean", gold_answer=False,
                      bucket="case_comparisons", answerability="answerable"),
        ]

    def _ids(self, rows: list[GoldRow]) -> set[str]:
        return {r.question_id for r in rows}

    def test_contract_slice_covers_all_answer_types(self) -> None:
        sliced = contract_slice(self.rows)
        types_present = {r.answer_type for r in sliced}
        self.assertEqual(types_present, {"boolean", "date", "number", "name", "names", "free_text"})

    def test_answer_slice_excludes_free_text(self) -> None:
        sliced = answer_slice(self.rows)
        types_present = {r.answer_type for r in sliced}
        self.assertNotIn("free_text", types_present)
        # Should still include the other 5 types
        self.assertTrue(types_present.issubset({"boolean", "date", "number", "name", "names"}))

    def test_retrieval_slice_includes_unanswerable(self) -> None:
        sliced = retrieval_slice(self.rows)
        ids = self._ids(sliced)
        self.assertIn("q-unans", ids)

    def test_challenger_slice_includes_adversarial_and_ambiguous(self) -> None:
        sliced = challenger_slice(self.rows)
        ids = self._ids(sliced)
        self.assertIn("q-adv", ids)
        self.assertIn("q-amb", ids)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestIntegration(unittest.TestCase):
    """End-to-end test: build synthetic data, score, verify EvalReport."""

    def _build_fixtures(self):
        """Build paired gold + submission rows for a small synthetic dataset."""
        page_a = PageRef(doc_id="doc-a", page_numbers=(1, 2))
        page_b = PageRef(doc_id="doc-b", page_numbers=(3,))

        golds = [
            # 1 - boolean correct
            make_gold(question_id="i1", answer_type="boolean", gold_answer=True,
                      bucket="law_and_document_extraction", answerability="answerable",
                      gold_primary_pages=(page_a,)),
            # 2 - boolean wrong
            make_gold(question_id="i2", answer_type="boolean", gold_answer=False,
                      bucket="case_comparisons", answerability="answerable",
                      gold_primary_pages=(page_b,)),
            # 3 - number correct (exact)
            make_gold(question_id="i3", answer_type="number", gold_answer=42,
                      bucket="law_and_document_extraction", answerability="answerable",
                      gold_primary_pages=(page_a,)),
            # 4 - date correct
            make_gold(question_id="i4", answer_type="date", gold_answer="2025-06-01",
                      bucket="case_party_extraction", answerability="answerable",
                      gold_primary_pages=(page_b,)),
            # 5 - name wrong
            make_gold(question_id="i5", answer_type="name", gold_answer="OLEXA",
                      bucket="cross_case_overlap", answerability="answerable",
                      gold_primary_pages=(page_a,)),
            # 6 - names correct
            make_gold(question_id="i6", answer_type="names", gold_answer=["Alpha", "Beta"],
                      bucket="case_outcome_summaries", answerability="answerable",
                      gold_primary_pages=(page_a,)),
            # 7 - free_text (always skipped)
            make_gold(question_id="i7", answer_type="free_text", gold_answer="Long answer",
                      bucket="law_and_document_extraction", answerability="answerable",
                      gold_primary_pages=(page_a,)),
            # 8 - unanswerable, null match
            make_gold(question_id="i8", answer_type="boolean", gold_answer=None,
                      bucket="adversarial_or_unanswerable", answerability="unanswerable",
                      gold_primary_pages=()),
        ]

        subs = [
            make_submission("i1", answer=True, retrieved_pages=(page_a,)),
            make_submission("i2", answer=True, retrieved_pages=(page_b,)),         # wrong
            make_submission("i3", answer=42, retrieved_pages=(page_a,)),
            make_submission("i4", answer="2025-06-01", retrieved_pages=(page_b,)),
            make_submission("i5", answer="WRONG", retrieved_pages=(page_a,)),       # wrong
            make_submission("i6", answer=["Beta", "Alpha"], retrieved_pages=(page_a,)),
            make_submission("i7", answer="Some text", retrieved_pages=(page_a,)),   # skipped
            make_submission("i8", answer=None, retrieved_pages=()),
        ]
        return golds, subs

    def test_score_submission_returns_eval_report(self) -> None:
        golds, subs = self._build_fixtures()
        report = score_submission(golds, subs)

        self.assertIsInstance(report, EvalReport)

    def test_score_submission_question_count(self) -> None:
        golds, subs = self._build_fixtures()
        report = score_submission(golds, subs)

        self.assertEqual(len(report.scores), len(golds))

    def test_score_submission_answer_accuracy(self) -> None:
        golds, subs = self._build_fixtures()
        report = score_submission(golds, subs)

        scored = {s.question_id: s for s in report.scores}

        # Correct answers
        self.assertTrue(scored["i1"].answer_correct)
        self.assertTrue(scored["i3"].answer_correct)
        self.assertTrue(scored["i4"].answer_correct)
        self.assertTrue(scored["i6"].answer_correct)
        self.assertTrue(scored["i8"].answer_correct)

        # Wrong answers
        self.assertFalse(scored["i2"].answer_correct)
        self.assertFalse(scored["i5"].answer_correct)

        # free_text always skipped
        self.assertFalse(scored["i7"].answer_correct)

    def test_score_submission_grounding_perfect_match(self) -> None:
        golds, subs = self._build_fixtures()
        report = score_submission(golds, subs)

        scored = {s.question_id: s for s in report.scores}

        # Rows where pred pages match gold pages should have f_beta = 1.0
        self.assertAlmostEqual(scored["i1"].grounding_f, 1.0)
        self.assertAlmostEqual(scored["i3"].grounding_f, 1.0)

    def test_score_submission_aggregate_accuracy_excludes_free_text(self) -> None:
        """Overall accuracy should exclude free_text rows from the denominator."""
        golds, subs = self._build_fixtures()
        report = score_submission(golds, subs)

        # Scorable rows (non-free_text): i1, i2, i3, i4, i5, i6, i8 = 7
        # Correct: i1, i3, i4, i6, i8 = 5
        expected_accuracy = 5 / 7
        self.assertAlmostEqual(report.accuracy, expected_accuracy, places=4)


if __name__ == "__main__":
    unittest.main()

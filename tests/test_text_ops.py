from __future__ import annotations

import unittest

from agentic_legal_rag.text_ops import count_sentences, normalize_iso_date, trim_free_text


class TextOpsTests(unittest.TestCase):
    def test_normalize_iso_date_accepts_long_date(self) -> None:
        self.assertEqual(normalize_iso_date("23 January 2026"), "2026-01-23")

    def test_trim_free_text_respects_limit(self) -> None:
        source = "word " * 100
        result = trim_free_text(source, max_chars=40)
        self.assertLessEqual(len(result), 40)
        self.assertTrue(result.endswith("..."))

    def test_count_sentences_counts_terminal_punctuation(self) -> None:
        self.assertEqual(count_sentences("One. Two? Three!"), 3)


if __name__ == "__main__":
    unittest.main()

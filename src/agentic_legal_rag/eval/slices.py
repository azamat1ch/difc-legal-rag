"""Eval slices: filtered subsets of gold rows for targeted evaluation.

Each function takes a list of GoldRow and returns a filtered list.
"""

from __future__ import annotations

from ..models import ANSWER_TYPES
from .types import GoldRow

# Buckets considered adversarial / hard for the challenger slice.
_CHALLENGER_BUCKETS = {
    "adversarial_or_unanswerable",
    "case_comparisons",
}


def contract_slice(rows: list[GoldRow]) -> list[GoldRow]:
    """At least one question per answer_type plus all unanswerable questions.

    Useful for fast contract and serializer validation.
    """
    seen_types: set[str] = set()
    selected: list[GoldRow] = []

    # First pass: collect all unanswerable.
    for row in rows:
        if row.answerability == "unanswerable":
            selected.append(row)
            seen_types.add(row.answer_type)

    # Second pass: ensure at least one per answer_type.
    for row in rows:
        if row.answer_type not in seen_types:
            selected.append(row)
            seen_types.add(row.answer_type)

    return selected


def retrieval_slice(rows: list[GoldRow]) -> list[GoldRow]:
    """All questions with non-empty gold pages plus all unanswerable.

    Useful for retrieval and grounding evaluation.
    """
    selected: list[GoldRow] = []
    for row in rows:
        if row.gold_primary_pages or row.answerability == "unanswerable":
            selected.append(row)
    return selected


def answer_slice(rows: list[GoldRow]) -> list[GoldRow]:
    """All deterministic questions (answer_type != free_text).

    Useful for exact answer correctness evaluation.
    """
    return [row for row in rows if row.answer_type != "free_text"]


def challenger_slice(rows: list[GoldRow]) -> list[GoldRow]:
    """Adversarial, ambiguous, case_comparisons, multi-doc, and low confidence.

    Useful for comparing serious candidate runtimes quickly.
    """
    selected: list[GoldRow] = []
    for row in rows:
        is_challenger = (
            row.answerability in {"adversarial", "ambiguous", "unanswerable"}
            or row.bucket in _CHALLENGER_BUCKETS
            or len(row.gold_primary_pages) > 1  # multi-doc
            or row.label_confidence == "low"
        )
        if is_challenger:
            selected.append(row)
    return selected

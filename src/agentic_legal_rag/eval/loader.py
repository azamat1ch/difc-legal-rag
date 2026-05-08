"""Loaders for gold manifest JSONL and submission artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from ..models import ANSWER_TYPES
from .types import GoldRow, PageRef, SubmissionRow


def _parse_page_refs(raw: list[dict[str, object]]) -> tuple[PageRef, ...]:
    """Convert a list of page reference dicts to a tuple of PageRef."""
    refs: list[PageRef] = []
    for entry in raw:
        doc_id = str(entry["doc_id"])
        page_numbers = tuple(int(p) for p in entry["page_numbers"])  # type: ignore[union-attr]
        refs.append(PageRef(doc_id=doc_id, page_numbers=page_numbers))
    return tuple(refs)


def load_gold_manifest(path: Path) -> list[GoldRow]:
    """Load a gold manifest JSONL file into a list of GoldRow.

    Each line is a JSON object with the canonical gold dataset row shape.
    Page reference dicts are converted to PageRef tuples.
    The answer_type field is validated against the known set.
    """
    rows: list[GoldRow] = []
    text = path.read_text(encoding="utf-8")
    for line_num, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)

        answer_type = str(raw["answer_type"])
        if answer_type not in ANSWER_TYPES:
            raise ValueError(
                f"Line {line_num}: unknown answer_type {answer_type!r}, "
                f"expected one of {sorted(ANSWER_TYPES)}"
            )

        gold_answer = raw.get("gold_answer")
        # Freeze list-type gold answers (e.g. names) into tuples for hashability.
        if isinstance(gold_answer, list):
            gold_answer = tuple(gold_answer)

        rows.append(
            GoldRow(
                question_id=str(raw["question_id"]),
                question_text=str(raw.get("question_text", "")),
                answer_type=answer_type,
                bucket=str(raw.get("bucket", "")),
                answerability=str(raw.get("answerability", "")),
                gold_answer=gold_answer,
                gold_primary_pages=_parse_page_refs(raw.get("gold_primary_pages") or []),
                gold_support_pages=_parse_page_refs(raw.get("gold_support_pages") or []),
                reference_free_text=str(raw.get("reference_free_text") or ""),
                notes=str(raw.get("notes") or ""),
                label_confidence=str(raw.get("label_confidence") or ""),
                review_status=str(raw.get("review_status") or ""),
            )
        )
    return rows


def load_submission_artifact(path: Path) -> list[SubmissionRow]:
    """Load a submission.json artifact into a list of SubmissionRow.

    The submission has a top-level ``answers`` list. Each answer entry
    contains ``question_id``, ``answer``, and ``telemetry`` with nested
    ``timing.ttft_ms``, ``retrieval.retrieved_chunk_pages``, and
    ``model_name``.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    answers_raw = data.get("answers", [])

    rows: list[SubmissionRow] = []
    for entry in answers_raw:
        question_id = str(entry["question_id"])
        answer = entry.get("answer")

        # Freeze list answers (names type) into tuples.
        if isinstance(answer, list):
            answer = tuple(answer)

        telemetry = entry.get("telemetry") or {}
        timing = telemetry.get("timing") or {}
        retrieval = telemetry.get("retrieval") or {}

        ttft_raw = timing.get("ttft_ms")
        ttft_ms = int(ttft_raw) if ttft_raw is not None else None

        model_name = telemetry.get("model_name")
        if model_name is not None:
            model_name = str(model_name)

        chunk_pages_raw = retrieval.get("retrieved_chunk_pages") or []
        retrieved_pages = _parse_page_refs(chunk_pages_raw)

        rows.append(
            SubmissionRow(
                question_id=question_id,
                answer=answer,
                retrieved_pages=retrieved_pages,
                ttft_ms=ttft_ms,
                model_name=model_name,
            )
        )
    return rows

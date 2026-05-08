"""Local contract enforcement around the vendored starter-kit serializers."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from ..models import Question
from ..text_ops import count_sentences, normalize_iso_date, trim_free_text
from .arlc import RetrievalRef, Telemetry, TimingMetrics, UsageMetrics, normalize_retrieved_pages

UNAVAILABLE_FREE_TEXT = "There is no information on this question in the provided documents."


def sanitize_answer(question: Question, answer: Any) -> Any:
    answer_type = question.answer_type
    if answer_type == "boolean":
        return answer if isinstance(answer, bool) else None
    if answer_type == "number":
        if isinstance(answer, bool):
            return None
        if isinstance(answer, int):
            return answer
        if isinstance(answer, float):
            return int(answer) if answer.is_integer() else round(answer, 4)
        return None
    if answer_type == "date":
        if answer is None:
            return None
        return normalize_iso_date(str(answer))
    if answer_type == "name":
        if answer is None:
            return None
        value = str(answer).strip()
        return value or None
    if answer_type == "names":
        if not answer or not isinstance(answer, list):
            return None
        values = [str(item).strip() for item in answer if str(item).strip()]
        return values or None
    if answer_type == "free_text":
        value = trim_free_text(str(answer or UNAVAILABLE_FREE_TEXT))
        if count_sentences(value) == 0:
            return UNAVAILABLE_FREE_TEXT
        if count_sentences(value) > 3:
            parts = value.split(". ")
            value = ". ".join(parts[:3]).strip()
            if value and value[-1] not in ".!?":
                value += "."
        return trim_free_text(value)
    raise ValueError(f"Unsupported answer_type: {answer_type}")


def build_telemetry(
    citations: list[tuple[str, int]],
    *,
    elapsed_start: float,
    input_tokens: int,
    output_tokens: int,
    model_name: str,
) -> Telemetry:
    elapsed_ms = max(1, int((perf_counter() - elapsed_start) * 1000))
    retrieval_refs = normalize_retrieved_pages(
        [RetrievalRef(doc_id=doc_id, page_numbers=[page_number]) for doc_id, page_number in citations]
    )
    return Telemetry(
        timing=TimingMetrics(ttft_ms=elapsed_ms, tpot_ms=0, total_time_ms=elapsed_ms),
        retrieval=retrieval_refs,
        usage=UsageMetrics(input_tokens=max(0, int(input_tokens)), output_tokens=max(0, int(output_tokens))),
        model_name=model_name,
    )


def validate_submission_row(question: Question, answer: Any, telemetry: Telemetry, doc_page_counts: dict[str, int]) -> None:
    sanitized = sanitize_answer(question, answer)
    if question.answer_type == "free_text":
        assert isinstance(sanitized, str)
        assert len(sanitized) <= 280
        assert 1 <= count_sentences(sanitized) <= 3
    if question.answer_type == "date" and sanitized is not None:
        assert normalize_iso_date(sanitized) == sanitized

    assert telemetry.timing.ttft_ms >= 0
    assert telemetry.timing.tpot_ms >= 0
    assert telemetry.timing.total_time_ms >= telemetry.timing.ttft_ms
    assert telemetry.usage.input_tokens >= 0
    assert telemetry.usage.output_tokens >= 0
    for ref in telemetry.retrieval:
        assert ref.doc_id in doc_page_counts
        assert ref.page_numbers
        for page_number in ref.page_numbers:
            assert 1 <= page_number <= doc_page_counts[ref.doc_id]

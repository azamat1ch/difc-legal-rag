"""Frozen dataclasses for the eval harness.

All types are immutable and use tuples (not lists) for hashability.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageRef:
    """Reference to one or more pages within a single document."""

    doc_id: str
    page_numbers: tuple[int, ...]


@dataclass(frozen=True)
class GoldRow:
    """One row from the gold manifest JSONL."""

    question_id: str
    answer_type: str
    gold_answer: object
    bucket: str = ""
    answerability: str = "answerable"
    gold_primary_pages: tuple[PageRef, ...] = ()
    gold_support_pages: tuple[PageRef, ...] = ()
    question_text: str = ""
    reference_free_text: str = ""
    notes: str = ""
    label_confidence: str = ""
    review_status: str = ""


@dataclass(frozen=True)
class SubmissionRow:
    """One answer from a submission artifact."""

    question_id: str
    answer: object
    retrieved_pages: tuple[PageRef, ...] = ()
    ttft_ms: int | None = None
    model_name: str | None = None


@dataclass(frozen=True)
class QuestionScore:
    """Per-question evaluation result."""

    question_id: str
    answer_type: str
    bucket: str
    answerability: str
    answer_correct: bool
    answer_detail: str
    grounding_precision: float
    grounding_recall: float
    grounding_f1: float
    contract_valid: bool
    contract_issues: tuple[str, ...] = ()

    @property
    def grounding_f(self) -> float:
        """Alias for grounding_f1."""
        return self.grounding_f1


@dataclass(frozen=True)
class EvalReport:
    """Aggregate evaluation report for one submission against a gold manifest."""

    artifact_path: str
    gold_manifest_path: str
    timestamp: str
    question_count: int
    scores: tuple[QuestionScore, ...]
    deterministic_accuracy: float
    deterministic_accuracy_by_type: dict[str, float]
    deterministic_accuracy_by_bucket: dict[str, float]
    grounding_mean: float
    grounding_by_type: dict[str, float]
    contract_valid_rate: float
    coverage: float
    unanswered_ids: tuple[str, ...]

    @property
    def accuracy(self) -> float:
        """Alias for deterministic_accuracy."""
        return self.deterministic_accuracy


@dataclass(frozen=True)
class CompareReport:
    """Side-by-side comparison of baseline vs candidate submissions."""

    baseline_path: str
    candidate_path: str
    gold_manifest_path: str
    timestamp: str
    baseline_report: EvalReport
    candidate_report: EvalReport
    regressions: tuple[tuple[str, str], ...]
    improvements: tuple[tuple[str, str], ...]

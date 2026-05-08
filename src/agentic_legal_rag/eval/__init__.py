"""Eval harness for agentic-legal-rag.

Re-exports all public names for convenient access.
"""

from .compare import compare_submissions
from .loader import load_gold_manifest, load_submission_artifact
from .report import (
    render_compare_report_json,
    render_compare_report_table,
    render_eval_report_json,
    render_eval_report_table,
)
from .scorer import (
    check_contract,
    score_answer,
    score_grounding,
    score_question,
    score_submission,
)
from .slices import answer_slice, challenger_slice, contract_slice, retrieval_slice
from .types import (
    CompareReport,
    EvalReport,
    GoldRow,
    PageRef,
    QuestionScore,
    SubmissionRow,
)

__all__ = [
    # Types
    "CompareReport",
    "EvalReport",
    "GoldRow",
    "PageRef",
    "QuestionScore",
    "SubmissionRow",
    # Loaders
    "load_gold_manifest",
    "load_submission_artifact",
    # Scoring
    "check_contract",
    "score_answer",
    "score_grounding",
    "score_question",
    "score_submission",
    # Slices
    "answer_slice",
    "challenger_slice",
    "contract_slice",
    "retrieval_slice",
    # Comparison
    "compare_submissions",
    # Reporting
    "render_compare_report_json",
    "render_compare_report_table",
    "render_eval_report_json",
    "render_eval_report_table",
]

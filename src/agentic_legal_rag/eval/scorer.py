"""Core scoring engine for the eval harness.

All functions are pure Python with no external dependencies.
No LLM calls, no API calls.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from .types import EvalReport, GoldRow, PageRef, QuestionScore, SubmissionRow


# ---------------------------------------------------------------------------
# Answer scoring
# ---------------------------------------------------------------------------


def score_answer(answer_type: str, gold_answer: object, predicted_answer: object) -> tuple[bool, str]:
    """Score a predicted answer against a gold answer.

    Returns (correct: bool, detail: str).
    """
    if answer_type == "free_text":
        return False, "skipped_free_text"

    # Handle None / unanswerable gold answers.
    if gold_answer is None:
        if predicted_answer is None:
            return True, "null_match"
        return False, f"gold_is_none_but_predicted={predicted_answer!r}"

    if predicted_answer is None:
        return False, f"predicted_none_for_gold={gold_answer!r}"

    if answer_type == "boolean":
        return _score_boolean(gold_answer, predicted_answer)
    if answer_type == "number":
        return _score_number(gold_answer, predicted_answer)
    if answer_type == "date":
        return _score_date(gold_answer, predicted_answer)
    if answer_type == "name":
        return _score_name(gold_answer, predicted_answer)
    if answer_type == "names":
        return _score_names(gold_answer, predicted_answer)

    return False, f"unknown_answer_type={answer_type}"


def _to_bool(value: object) -> bool | None:
    """Coerce a value to bool if possible."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"true", "yes", "1"}:
            return True
        if lower in {"false", "no", "0"}:
            return False
    return None


def _score_boolean(gold: object, predicted: object) -> tuple[bool, str]:
    gold_bool = _to_bool(gold)
    pred_bool = _to_bool(predicted)
    if gold_bool is None:
        return False, f"gold_not_boolean={gold!r}"
    if pred_bool is None:
        return False, f"predicted_not_boolean={predicted!r}"
    if gold_bool == pred_bool:
        return True, "exact_match"
    return False, f"mismatch_gold={gold_bool}_pred={pred_bool}"


def _to_number(value: object) -> float | None:
    """Coerce a value to float if possible."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _score_number(gold: object, predicted: object) -> tuple[bool, str]:
    gold_num = _to_number(gold)
    pred_num = _to_number(predicted)
    if gold_num is None:
        return False, f"gold_not_number={gold!r}"
    if pred_num is None:
        return False, f"predicted_not_number={predicted!r}"

    # Zero requires exact zero.
    if gold_num == 0.0:
        if pred_num == 0.0:
            return True, "exact_zero"
        return False, f"gold_zero_pred={pred_num}"

    # 1% relative tolerance, using abs(gold) as reference (handles negatives).
    tolerance = abs(gold_num) * 0.01
    if abs(gold_num - pred_num) <= tolerance:
        return True, f"within_1pct_tol={tolerance}"
    return False, f"outside_1pct_gold={gold_num}_pred={pred_num}"


def _score_date(gold: object, predicted: object) -> tuple[bool, str]:
    gold_str = str(gold).strip()
    pred_str = str(predicted).strip()
    if gold_str == pred_str:
        return True, "exact_match"
    return False, f"mismatch_gold={gold_str}_pred={pred_str}"


def _score_name(gold: object, predicted: object) -> tuple[bool, str]:
    gold_str = str(gold).strip().lower()
    pred_str = str(predicted).strip().lower()
    if gold_str == pred_str:
        return True, "exact_match"
    return False, f"mismatch_gold={gold!r}_pred={predicted!r}"


def _normalize_name(name: object) -> str:
    """Normalize a name string for comparison."""
    return str(name).strip().lower()


def _score_names(gold: object, predicted: object) -> tuple[bool, str]:
    gold_set = _to_name_set(gold)
    pred_set = _to_name_set(predicted)

    if gold_set is None:
        return False, f"gold_not_iterable={gold!r}"
    if pred_set is None:
        return False, f"predicted_not_iterable={predicted!r}"

    if not gold_set and not pred_set:
        return True, "both_empty"
    if not gold_set or not pred_set:
        return False, f"one_empty_gold={gold!r}_pred={predicted!r}"

    # Jaccard similarity == 1.0 means exact set match.
    intersection = gold_set & pred_set
    union = gold_set | pred_set
    jaccard = len(intersection) / len(union)

    if jaccard == 1.0:
        return True, "jaccard_1.0"
    return False, f"jaccard={jaccard:.3f}_missing={gold_set - pred_set}_extra={pred_set - gold_set}"


def _to_name_set(value: object) -> set[str] | None:
    """Coerce a value to a set of normalized name strings."""
    if isinstance(value, (list, tuple)):
        return {_normalize_name(v) for v in value}
    if isinstance(value, str):
        # Attempt to treat as a single-item set.
        return {_normalize_name(value)}
    return None


# ---------------------------------------------------------------------------
# Grounding scoring
# ---------------------------------------------------------------------------


def _flatten_page_refs(refs: tuple[PageRef, ...]) -> set[tuple[str, int]]:
    """Flatten page refs to a set of (doc_id, page_number) pairs."""
    pairs: set[tuple[str, int]] = set()
    for ref in refs:
        for page in ref.page_numbers:
            pairs.add((ref.doc_id, page))
    return pairs


def score_grounding(
    gold_pages: tuple[PageRef, ...],
    predicted_pages: tuple[PageRef, ...],
) -> tuple[float, float, float]:
    """Score grounding by comparing gold and predicted page sets.

    Returns (precision, recall, f_beta) with beta=2.5.
    """
    gold_set = _flatten_page_refs(gold_pages)
    pred_set = _flatten_page_refs(predicted_pages)

    # Both empty -> perfect.
    if not gold_set and not pred_set:
        return 1.0, 1.0, 1.0

    # One empty, other not -> zero.
    if not gold_set or not pred_set:
        return 0.0, 0.0, 0.0

    intersection = gold_set & pred_set
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(gold_set)

    # F-beta with beta=2.5 (heavily favors recall).
    beta = 2.5
    beta_sq = beta * beta
    if precision + recall == 0.0:
        f_beta = 0.0
    else:
        f_beta = (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)

    return precision, recall, f_beta


# ---------------------------------------------------------------------------
# Contract checking
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def check_contract(gold: GoldRow, submission: SubmissionRow) -> tuple[bool, tuple[str, ...]]:
    """Check submission contract compliance against the gold row.

    Returns (valid: bool, issues: tuple[str, ...]).
    """
    issues: list[str] = []

    answer = submission.answer
    answer_type = gold.answer_type

    # Type compatibility checks.
    if answer is not None:
        if answer_type == "boolean":
            if _to_bool(answer) is None:
                issues.append(f"boolean_answer_not_bool: {answer!r}")

        elif answer_type == "number":
            if _to_number(answer) is None:
                issues.append(f"number_answer_not_numeric: {answer!r}")

        elif answer_type == "date":
            date_str = str(answer).strip()
            if not _DATE_RE.match(date_str):
                issues.append(f"date_format_invalid: {answer!r}")
            else:
                # Validate it is a real date.
                try:
                    datetime.strptime(date_str, "%Y-%m-%d")
                except ValueError:
                    issues.append(f"date_value_invalid: {answer!r}")

        elif answer_type == "name":
            if not isinstance(answer, str):
                issues.append(f"name_answer_not_string: {type(answer).__name__}")

        elif answer_type == "names":
            if not isinstance(answer, (list, tuple)):
                issues.append(f"names_answer_not_list: {type(answer).__name__}")

        elif answer_type == "free_text":
            if isinstance(answer, str) and len(answer) > 280:
                issues.append(f"free_text_too_long: {len(answer)} chars (max 280)")

    return len(issues) == 0, tuple(issues)


# ---------------------------------------------------------------------------
# Question-level and submission-level scoring
# ---------------------------------------------------------------------------


def score_question(gold: GoldRow, submission: SubmissionRow) -> QuestionScore:
    """Score one question: answer correctness, grounding, and contract."""
    answer_correct, answer_detail = score_answer(
        gold.answer_type, gold.gold_answer, submission.answer
    )
    precision, recall, f1 = score_grounding(
        gold.gold_primary_pages, submission.retrieved_pages
    )
    contract_valid, contract_issues = check_contract(gold, submission)

    return QuestionScore(
        question_id=gold.question_id,
        answer_type=gold.answer_type,
        bucket=gold.bucket,
        answerability=gold.answerability,
        answer_correct=answer_correct,
        answer_detail=answer_detail,
        grounding_precision=precision,
        grounding_recall=recall,
        grounding_f1=f1,
        contract_valid=contract_valid,
        contract_issues=contract_issues,
    )


def score_submission(
    gold_rows: list[GoldRow],
    submission_rows: list[SubmissionRow],
    artifact_path: str | Path = "",
    gold_path: str | Path = "",
) -> EvalReport:
    """Score a full submission against the gold manifest.

    Returns an EvalReport with aggregate metrics.
    Questions in gold but missing from submission are tracked as unanswered.
    Questions in submission but not in gold are silently ignored.
    """
    sub_by_id: dict[str, SubmissionRow] = {row.question_id: row for row in submission_rows}

    scores: list[QuestionScore] = []
    unanswered: list[str] = []

    for gold in gold_rows:
        sub = sub_by_id.get(gold.question_id)
        if sub is None:
            unanswered.append(gold.question_id)
            continue
        scores.append(score_question(gold, sub))

    # Aggregate: deterministic accuracy (excludes free_text).
    det_scores = [s for s in scores if s.answer_type != "free_text"]
    det_accuracy = _safe_mean([float(s.answer_correct) for s in det_scores])

    det_by_type: dict[str, float] = {}
    det_by_bucket: dict[str, float] = {}
    for answer_type in sorted({s.answer_type for s in det_scores}):
        typed = [s for s in det_scores if s.answer_type == answer_type]
        det_by_type[answer_type] = _safe_mean([float(s.answer_correct) for s in typed])
    for bucket in sorted({s.bucket for s in det_scores}):
        bucketed = [s for s in det_scores if s.bucket == bucket]
        det_by_bucket[bucket] = _safe_mean([float(s.answer_correct) for s in bucketed])

    # Grounding mean F1.
    grounding_mean = _safe_mean([s.grounding_f1 for s in scores])
    grounding_by_type: dict[str, float] = {}
    for answer_type in sorted({s.answer_type for s in scores}):
        typed = [s for s in scores if s.answer_type == answer_type]
        grounding_by_type[answer_type] = _safe_mean([s.grounding_f1 for s in typed])

    # Contract valid rate.
    contract_valid_rate = _safe_mean([float(s.contract_valid) for s in scores])

    # Coverage: fraction of gold questions answered.
    total_gold = len(gold_rows)
    coverage = len(scores) / total_gold if total_gold > 0 else 0.0

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return EvalReport(
        artifact_path=str(artifact_path),
        gold_manifest_path=str(gold_path),
        timestamp=timestamp,
        question_count=total_gold,
        scores=tuple(scores),
        deterministic_accuracy=det_accuracy,
        deterministic_accuracy_by_type=det_by_type,
        deterministic_accuracy_by_bucket=det_by_bucket,
        grounding_mean=grounding_mean,
        grounding_by_type=grounding_by_type,
        contract_valid_rate=contract_valid_rate,
        coverage=coverage,
        unanswered_ids=tuple(unanswered),
    )


def _safe_mean(values: list[float]) -> float:
    """Return the mean, or 0.0 if the list is empty."""
    if not values:
        return 0.0
    return sum(values) / len(values)

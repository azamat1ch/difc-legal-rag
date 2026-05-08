"""Comparison of baseline vs candidate submissions against gold."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .scorer import score_submission
from .types import CompareReport, GoldRow, SubmissionRow


def compare_submissions(
    gold_rows: list[GoldRow],
    baseline_rows: list[SubmissionRow],
    candidate_rows: list[SubmissionRow],
    baseline_path: str | Path = "",
    candidate_path: str | Path = "",
    gold_path: str | Path = "",
) -> CompareReport:
    """Score both submissions and find per-question regressions and improvements.

    A regression is a question where the baseline was correct but the candidate
    is not (answer or grounding). An improvement is the reverse.

    Returns a CompareReport with both full reports and the diff lists.
    """
    baseline_report = score_submission(
        gold_rows, baseline_rows,
        artifact_path=baseline_path, gold_path=gold_path,
    )
    candidate_report = score_submission(
        gold_rows, candidate_rows,
        artifact_path=candidate_path, gold_path=gold_path,
    )

    base_by_id = {s.question_id: s for s in baseline_report.scores}
    cand_by_id = {s.question_id: s for s in candidate_report.scores}

    all_ids = sorted(set(base_by_id.keys()) | set(cand_by_id.keys()))

    regressions: list[tuple[str, str]] = []
    improvements: list[tuple[str, str]] = []

    for qid in all_ids:
        base = base_by_id.get(qid)
        cand = cand_by_id.get(qid)

        if base is None or cand is None:
            # One side is missing -- not a regression or improvement, just
            # a coverage difference.
            if base is not None and cand is None:
                regressions.append((qid, "missing_from_candidate"))
            elif cand is not None and base is None:
                improvements.append((qid, "new_in_candidate"))
            continue

        # Answer correctness change.
        if base.answer_correct and not cand.answer_correct:
            regressions.append((qid, f"answer_regressed: {cand.answer_detail}"))
        elif not base.answer_correct and cand.answer_correct:
            improvements.append((qid, f"answer_improved: {cand.answer_detail}"))

        # Grounding F1 change (significant = > 0.1 delta).
        f1_delta = cand.grounding_f1 - base.grounding_f1
        if f1_delta < -0.1:
            regressions.append(
                (qid, f"grounding_regressed: {base.grounding_f1:.3f} -> {cand.grounding_f1:.3f}")
            )
        elif f1_delta > 0.1:
            improvements.append(
                (qid, f"grounding_improved: {base.grounding_f1:.3f} -> {cand.grounding_f1:.3f}")
            )

        # Contract validity change.
        if base.contract_valid and not cand.contract_valid:
            regressions.append((qid, f"contract_regressed: {cand.contract_issues}"))
        elif not base.contract_valid and cand.contract_valid:
            improvements.append((qid, "contract_fixed"))

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return CompareReport(
        baseline_path=str(baseline_path),
        candidate_path=str(candidate_path),
        gold_manifest_path=str(gold_path),
        timestamp=timestamp,
        baseline_report=baseline_report,
        candidate_report=candidate_report,
        regressions=tuple(regressions),
        improvements=tuple(improvements),
    )

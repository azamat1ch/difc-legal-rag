"""Rendering functions for eval and comparison reports.

Outputs JSON-serializable dicts and human-readable table strings.
"""

from __future__ import annotations

from .types import CompareReport, EvalReport, QuestionScore


# ---------------------------------------------------------------------------
# EvalReport rendering
# ---------------------------------------------------------------------------


def render_eval_report_json(report: EvalReport) -> dict:
    """Convert an EvalReport to a JSON-serializable dict."""
    return {
        "artifact_path": report.artifact_path,
        "gold_manifest_path": report.gold_manifest_path,
        "timestamp": report.timestamp,
        "question_count": report.question_count,
        "coverage": round(report.coverage, 4),
        "deterministic_accuracy": round(report.deterministic_accuracy, 4),
        "deterministic_accuracy_by_type": {
            k: round(v, 4) for k, v in report.deterministic_accuracy_by_type.items()
        },
        "deterministic_accuracy_by_bucket": {
            k: round(v, 4) for k, v in report.deterministic_accuracy_by_bucket.items()
        },
        "grounding_mean_f1": round(report.grounding_mean, 4),
        "grounding_by_type": {
            k: round(v, 4) for k, v in report.grounding_by_type.items()
        },
        "contract_valid_rate": round(report.contract_valid_rate, 4),
        "unanswered_count": len(report.unanswered_ids),
        "unanswered_ids": list(report.unanswered_ids),
        "scores": [_question_score_to_dict(s) for s in report.scores],
    }


def _question_score_to_dict(score: QuestionScore) -> dict:
    return {
        "question_id": score.question_id,
        "answer_type": score.answer_type,
        "bucket": score.bucket,
        "answerability": score.answerability,
        "answer_correct": score.answer_correct,
        "answer_detail": score.answer_detail,
        "grounding_precision": round(score.grounding_precision, 4),
        "grounding_recall": round(score.grounding_recall, 4),
        "grounding_f1": round(score.grounding_f1, 4),
        "contract_valid": score.contract_valid,
        "contract_issues": list(score.contract_issues),
    }


def render_eval_report_table(report: EvalReport) -> str:
    """Render a human-readable summary table for an EvalReport."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("EVAL REPORT")
    lines.append("=" * 72)
    lines.append(f"Artifact:   {report.artifact_path}")
    lines.append(f"Gold:       {report.gold_manifest_path}")
    lines.append(f"Timestamp:  {report.timestamp}")
    lines.append(f"Questions:  {report.question_count}")
    lines.append(f"Answered:   {len(report.scores)}")
    lines.append(f"Coverage:   {report.coverage:.1%}")
    lines.append("")

    # Top-line metrics.
    lines.append("-" * 72)
    lines.append("TOP-LINE METRICS")
    lines.append("-" * 72)
    lines.append(f"  Deterministic accuracy:  {report.deterministic_accuracy:.1%}")
    lines.append(f"  Grounding mean F1:       {report.grounding_mean:.3f}")
    lines.append(f"  Contract valid rate:     {report.contract_valid_rate:.1%}")
    lines.append("")

    # Accuracy by type.
    lines.append("-" * 72)
    lines.append("DETERMINISTIC ACCURACY BY TYPE")
    lines.append("-" * 72)
    for atype, acc in sorted(report.deterministic_accuracy_by_type.items()):
        lines.append(f"  {atype:<12s}  {acc:.1%}")
    lines.append("")

    # Accuracy by bucket.
    lines.append("-" * 72)
    lines.append("DETERMINISTIC ACCURACY BY BUCKET")
    lines.append("-" * 72)
    for bucket, acc in sorted(report.deterministic_accuracy_by_bucket.items()):
        lines.append(f"  {bucket:<34s}  {acc:.1%}")
    lines.append("")

    # Grounding by type.
    lines.append("-" * 72)
    lines.append("GROUNDING F1 BY TYPE")
    lines.append("-" * 72)
    for atype, f1 in sorted(report.grounding_by_type.items()):
        lines.append(f"  {atype:<12s}  {f1:.3f}")
    lines.append("")

    # Unanswered.
    if report.unanswered_ids:
        lines.append("-" * 72)
        lines.append(f"UNANSWERED ({len(report.unanswered_ids)})")
        lines.append("-" * 72)
        for qid in report.unanswered_ids:
            lines.append(f"  {qid}")
        lines.append("")

    # Contract issues.
    contract_issues = [s for s in report.scores if not s.contract_valid]
    if contract_issues:
        lines.append("-" * 72)
        lines.append(f"CONTRACT ISSUES ({len(contract_issues)})")
        lines.append("-" * 72)
        for s in contract_issues:
            lines.append(f"  {s.question_id[:16]}...  {', '.join(s.contract_issues)}")
        lines.append("")

    # Wrong answers (deterministic only).
    wrong = [
        s for s in report.scores
        if s.answer_type != "free_text" and not s.answer_correct
    ]
    if wrong:
        lines.append("-" * 72)
        lines.append(f"WRONG DETERMINISTIC ANSWERS ({len(wrong)})")
        lines.append("-" * 72)
        for s in wrong:
            lines.append(f"  {s.question_id[:16]}...  {s.answer_type:<10s}  {s.answer_detail}")
        lines.append("")

    lines.append("=" * 72)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CompareReport rendering
# ---------------------------------------------------------------------------


def render_compare_report_json(report: CompareReport) -> dict:
    """Convert a CompareReport to a JSON-serializable dict."""
    return {
        "baseline_path": report.baseline_path,
        "candidate_path": report.candidate_path,
        "gold_manifest_path": report.gold_manifest_path,
        "timestamp": report.timestamp,
        "baseline": _summary_dict(report.baseline_report),
        "candidate": _summary_dict(report.candidate_report),
        "regressions": [{"question_id": qid, "detail": detail} for qid, detail in report.regressions],
        "improvements": [{"question_id": qid, "detail": detail} for qid, detail in report.improvements],
    }


def _summary_dict(report: EvalReport) -> dict:
    """Extract top-line summary from an EvalReport."""
    return {
        "deterministic_accuracy": round(report.deterministic_accuracy, 4),
        "grounding_mean_f1": round(report.grounding_mean, 4),
        "contract_valid_rate": round(report.contract_valid_rate, 4),
        "coverage": round(report.coverage, 4),
        "unanswered_count": len(report.unanswered_ids),
    }


def render_compare_report_table(report: CompareReport) -> str:
    """Render a human-readable side-by-side diff table for a CompareReport."""
    b = report.baseline_report
    c = report.candidate_report

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("COMPARISON REPORT")
    lines.append("=" * 72)
    lines.append(f"Baseline:   {report.baseline_path}")
    lines.append(f"Candidate:  {report.candidate_path}")
    lines.append(f"Gold:       {report.gold_manifest_path}")
    lines.append(f"Timestamp:  {report.timestamp}")
    lines.append("")

    # Side-by-side metrics.
    lines.append("-" * 72)
    hdr = f"{'Metric':<30s}  {'Baseline':>10s}  {'Candidate':>10s}  {'Delta':>10s}"
    lines.append(hdr)
    lines.append("-" * 72)

    metrics = [
        ("Det. accuracy", b.deterministic_accuracy, c.deterministic_accuracy, True),
        ("Grounding F1", b.grounding_mean, c.grounding_mean, False),
        ("Contract valid", b.contract_valid_rate, c.contract_valid_rate, True),
        ("Coverage", b.coverage, c.coverage, True),
    ]
    for name, bv, cv, is_pct in metrics:
        delta = cv - bv
        if is_pct:
            lines.append(
                f"  {name:<28s}  {bv:>9.1%}  {cv:>9.1%}  {_delta_str(delta, pct=True):>10s}"
            )
        else:
            lines.append(
                f"  {name:<28s}  {bv:>10.3f}  {cv:>10.3f}  {_delta_str(delta):>10s}"
            )
    lines.append("")

    # Regressions.
    lines.append("-" * 72)
    lines.append(f"REGRESSIONS ({len(report.regressions)})")
    lines.append("-" * 72)
    if report.regressions:
        for qid, detail in report.regressions:
            lines.append(f"  {qid[:16]}...  {detail}")
    else:
        lines.append("  (none)")
    lines.append("")

    # Improvements.
    lines.append("-" * 72)
    lines.append(f"IMPROVEMENTS ({len(report.improvements)})")
    lines.append("-" * 72)
    if report.improvements:
        for qid, detail in report.improvements:
            lines.append(f"  {qid[:16]}...  {detail}")
    else:
        lines.append("  (none)")
    lines.append("")

    lines.append("=" * 72)
    return "\n".join(lines)


def _delta_str(delta: float, pct: bool = False) -> str:
    """Format a delta value with a sign prefix."""
    if pct:
        text = f"{abs(delta):.1%}"
    else:
        text = f"{abs(delta):.3f}"

    if delta > 0:
        return f"+{text}"
    if delta < 0:
        return f"-{text}"
    return f" {text}"

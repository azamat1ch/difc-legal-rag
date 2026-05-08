#!/usr/bin/env python3
"""
Evaluate labeler skill outputs against the gold manifest.

Computes per-question and aggregate page-level F-beta (β=2.5)
to calibrate labeler accuracy before the final phase.

Usage:
    # Evaluate all outputs in a directory against the gold manifest
    python scripts/eval_gold_labeler.py \
        --outputs artifacts/skill-calibration/labeler-det/ \
        --gold data/processed/labels/warmup_gold_manifest.jsonl

    # Evaluate a single question
    python scripts/eval_gold_labeler.py \
        --outputs artifacts/skill-calibration/labeler-det/QUESTION_ID.json \
        --gold data/processed/labels/warmup_gold_manifest.jsonl

    # Include answer correctness check
    python scripts/eval_gold_labeler.py \
        --outputs artifacts/skill-calibration/labeler-det/ \
        --gold data/processed/labels/warmup_gold_manifest.jsonl \
        --check-answers
"""

import argparse
import json
import sys
from pathlib import Path


BETA = 2.5


def pages_to_set(pages_list: list[dict]) -> set[tuple[str, int]]:
    """Convert gold_primary_pages list to a set of (doc_id, page_number) tuples."""
    result = set()
    for entry in pages_list:
        doc_id = entry["doc_id"]
        for pn in entry["page_numbers"]:
            result.add((doc_id, pn))
    return result


def compute_fbeta(predicted: set, gold: set, beta: float = BETA) -> dict:
    """Compute F-beta score between predicted and gold page sets."""
    if not predicted and not gold:
        return {"f_beta": 1.0, "precision": 1.0, "recall": 1.0,
                "tp": 0, "fp": 0, "fn": 0}

    if not predicted and gold:
        return {"f_beta": 0.0, "precision": 0.0, "recall": 0.0,
                "tp": 0, "fp": 0, "fn": len(gold)}

    if predicted and not gold:
        return {"f_beta": 0.0, "precision": 0.0, "recall": 0.0,
                "tp": 0, "fp": len(predicted), "fn": 0}

    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall == 0:
        f_beta = 0.0
    else:
        beta_sq = beta ** 2
        f_beta = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)

    return {
        "f_beta": round(f_beta, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def check_answer(predicted_answer, gold_answer, answer_type: str) -> dict:
    """Check if the predicted answer matches the gold answer."""
    if answer_type == "free_text":
        # Free-text: just report, don't score exact match
        return {
            "match": "n/a",
            "predicted": str(predicted_answer)[:100],
            "gold": str(gold_answer)[:100],
        }

    # Deterministic: exact match after normalization
    if predicted_answer is None and gold_answer is None:
        return {"match": True}

    if answer_type == "boolean":
        match = predicted_answer == gold_answer
    elif answer_type == "number":
        try:
            match = float(predicted_answer) == float(gold_answer)
        except (TypeError, ValueError):
            match = False
    elif answer_type == "names":
        try:
            pred_set = set(str(s).strip().lower() for s in predicted_answer)
            gold_set = set(str(s).strip().lower() for s in gold_answer)
            match = pred_set == gold_set
        except (TypeError, AttributeError):
            match = False
    else:
        # date, name: string comparison
        match = str(predicted_answer).strip().lower() == str(gold_answer).strip().lower()

    return {
        "match": match,
        "predicted": predicted_answer,
        "gold": gold_answer,
    }


def load_gold_manifest(gold_path: Path) -> dict[str, dict]:
    """Load gold manifest indexed by question_id."""
    manifest = {}
    with open(gold_path) as f:
        for line in f:
            row = json.loads(line)
            manifest[row["question_id"]] = row
    return manifest


def load_outputs(outputs_path: Path) -> list[dict]:
    """Load labeler outputs from a file or directory of JSON files."""
    if outputs_path.is_file():
        with open(outputs_path) as f:
            return [json.loads(f.read())]

    results = []
    for p in sorted(outputs_path.glob("*.json")):
        with open(p) as f:
            try:
                results.append(json.loads(f.read()))
            except json.JSONDecodeError:
                print(f"  WARN: skipping invalid JSON: {p}", file=sys.stderr)
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate labeler outputs against gold manifest")
    parser.add_argument("--outputs", required=True, help="Path to output file or directory")
    parser.add_argument("--gold", required=True, help="Path to gold manifest JSONL")
    parser.add_argument("--check-answers", action="store_true", help="Also check answer correctness")
    parser.add_argument("--json-out", help="Write results as JSON to this path")
    args = parser.parse_args()

    gold = load_gold_manifest(Path(args.gold))
    outputs = load_outputs(Path(args.outputs))

    if not outputs:
        print("No outputs found.", file=sys.stderr)
        sys.exit(1)

    results = []
    total_fbeta = 0.0
    total_recall = 0.0
    total_precision = 0.0
    answer_correct = 0
    answer_total = 0
    bucket_correct = 0

    print(f"\n{'='*80}")
    print(f"  Labeler Eval: {len(outputs)} questions against gold manifest")
    print(f"{'='*80}\n")

    for out in outputs:
        qid = out["question_id"]
        if qid not in gold:
            print(f"  WARN: {qid[:12]}... not in gold manifest, skipping")
            continue

        gold_row = gold[qid]

        pred_pages = pages_to_set(out.get("gold_primary_pages", []))
        gold_pages = pages_to_set(gold_row.get("gold_primary_pages", []))

        metrics = compute_fbeta(pred_pages, gold_pages)
        total_fbeta += metrics["f_beta"]
        total_recall += metrics["recall"]
        total_precision += metrics["precision"]

        result = {
            "question_id": qid,
            "question_text": out.get("question_text", "")[:80],
            "answer_type": out.get("answer_type", gold_row.get("answer_type")),
            "bucket": out.get("bucket", ""),
            "pages": metrics,
        }

        # Answer check
        if args.check_answers:
            ans_check = check_answer(
                out.get("gold_answer"),
                gold_row.get("gold_answer"),
                gold_row.get("answer_type", ""),
            )
            result["answer"] = ans_check
            if ans_check.get("match") is True:
                answer_correct += 1
            if ans_check.get("match") is not None and ans_check["match"] != "n/a":
                answer_total += 1

        # Bucket check
        if out.get("bucket") == gold_row.get("bucket"):
            bucket_correct += 1

        results.append(result)

        # Print per-question
        status = "OK" if metrics["f_beta"] == 1.0 else "MISS" if metrics["f_beta"] < 1.0 else "?"
        extra = ""
        if metrics["fn"] > 0:
            extra += f" missing={metrics['fn']}"
        if metrics["fp"] > 0:
            extra += f" extra={metrics['fp']}"
        if args.check_answers and result.get("answer", {}).get("match") is False:
            extra += " WRONG_ANSWER"

        print(f"  [{status:4s}] {qid[:12]}... F={metrics['f_beta']:.3f} "
              f"P={metrics['precision']:.3f} R={metrics['recall']:.3f}{extra}")

    n = len(results)
    if n == 0:
        print("\nNo results to aggregate.")
        sys.exit(1)

    print(f"\n{'─'*80}")
    print(f"  AGGREGATE ({n} questions)")
    print(f"{'─'*80}")
    print(f"  Page F-beta (β=2.5):  {total_fbeta/n:.4f}")
    print(f"  Page Recall:          {total_recall/n:.4f}")
    print(f"  Page Precision:       {total_precision/n:.4f}")
    print(f"  Perfect pages:        {sum(1 for r in results if r['pages']['f_beta'] == 1.0)}/{n}")
    print(f"  Bucket accuracy:      {bucket_correct}/{n}")

    if args.check_answers and answer_total > 0:
        print(f"  Answer accuracy:      {answer_correct}/{answer_total}")

    # Failures breakdown
    failures = [r for r in results if r["pages"]["f_beta"] < 1.0]
    if failures:
        print(f"\n  Page failures ({len(failures)}):")
        for r in failures:
            p = r["pages"]
            print(f"    {r['question_id'][:12]}... F={p['f_beta']:.3f} "
                  f"tp={p['tp']} fp={p['fp']} fn={p['fn']} "
                  f"[{r.get('bucket', '?')}]")

    if args.json_out:
        report = {
            "n_questions": n,
            "aggregate": {
                "page_f_beta": round(total_fbeta / n, 4),
                "page_recall": round(total_recall / n, 4),
                "page_precision": round(total_precision / n, 4),
                "perfect_pages": sum(1 for r in results if r["pages"]["f_beta"] == 1.0),
                "bucket_accuracy": bucket_correct,
            },
            "per_question": results,
        }
        if args.check_answers and answer_total > 0:
            report["aggregate"]["answer_accuracy"] = answer_correct
            report["aggregate"]["answer_total"] = answer_total

        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n  Report written to: {args.json_out}")

    print()


if __name__ == "__main__":
    main()

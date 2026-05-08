#!/usr/bin/env python3
"""Tune answer LLM: cache full pipeline answers, analyze accuracy + grounding.

Two modes:
  --cache-answers [--tag TAG] [--qids QID,...]   Run answer LLM, cache results (incremental)
  --analyze [--tag TAG]                            Score + failure analysis (no LLM)

Workflow:
  1. Edit prompts.py
  2. python scripts/tune_answer_llm.py --cache-answers --tag v1
  3. python scripts/tune_answer_llm.py --analyze --tag v1
  4. Fix prompt for specific failures
  5. python scripts/tune_answer_llm.py --cache-answers --tag v1 --qids <failed_ids>
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_legal_rag.config import load_local_env
load_local_env()

from agentic_legal_rag.answering.pipeline import (
    _CORPUS_SCAN_RE,
    _SELECTOR_ACTIVATION,
    _SELECTOR_SCORE,
    _SELECTOR_SCORE_DEFAULT,
    PipelineAnswerer,
    effective_k,
    classify_route,
)
from agentic_legal_rag.answering.llm import CerebrasClient
from agentic_legal_rag.eval.scorer import score_answer, score_grounding
from agentic_legal_rag.eval.types import PageRef

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CACHE_DIR = Path("artifacts/cache")
PLANS_CACHE = CACHE_DIR / "plans.json"
SELECTOR_CACHE = CACHE_DIR / "selector_scores.json"
DEFAULT_GOLD_PATH = Path("data/processed/labels/warmup_gold_manifest.jsonl")


def answers_path(tag: str) -> Path:
    return CACHE_DIR / f"answers_{tag}.json"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_gold(path: Path) -> dict[str, dict]:
    """Load gold manifest as {question_id: row_dict}."""
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["question_id"]] = row
    return rows


def load_plans() -> dict[str, dict]:
    raw = json.loads(PLANS_CACHE.read_text())
    return {e["question_id"]: e for e in raw}


def load_selector() -> dict[str, dict]:
    """Load selector scores as {question_id: entry}."""
    raw = json.loads(SELECTOR_CACHE.read_text())
    return {e["question_id"]: e for e in raw}


def _build_selector_lookup(entry: dict) -> dict[tuple[str, int], int]:
    """Build (doc_id, page_number) -> raw score (0-10) from selector entry."""
    lookup: dict[tuple[str, int], int] = {}
    refs = entry.get("candidate_page_refs", [])
    for idx_str, score in entry.get("selector_scores", {}).items():
        idx = int(idx_str) - 1
        if 0 <= idx < len(refs):
            lookup[(refs[idx][0], refs[idx][1])] = int(score)
    return lookup


def _gold_page_set(gold_row: dict) -> set[tuple[str, int]]:
    """Extract gold page set from manifest row."""
    pages = set()
    for ref in gold_row.get("gold_primary_pages", []):
        doc_id = ref["doc_id"]
        for pn in ref["page_numbers"]:
            pages.add((doc_id, pn))
    return pages


def _to_page_refs(citations: list) -> tuple[PageRef, ...]:
    """Convert [[doc_id, pn], ...] to tuple[PageRef, ...]."""
    by_doc: dict[str, list[int]] = {}
    for item in citations:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            by_doc.setdefault(item[0], []).append(item[1])
    return tuple(
        PageRef(doc_id=d, page_numbers=tuple(sorted(set(pns))))
        for d, pns in by_doc.items()
    )


def _gold_to_page_refs(gold_row: dict) -> tuple[PageRef, ...]:
    """Convert gold_primary_pages to tuple[PageRef, ...]."""
    refs = []
    for ref in gold_row.get("gold_primary_pages", []):
        refs.append(PageRef(doc_id=ref["doc_id"], page_numbers=tuple(ref["page_numbers"])))
    return tuple(refs)


# ---------------------------------------------------------------------------
# Replay retrieval + selector → evidence pages
# ---------------------------------------------------------------------------

def get_evidence(
    qid: str,
    plan_entry: dict,
    sel_entry: dict,
    searcher,
) -> tuple[list[tuple[str, int]], list[dict], str, list[str]]:
    """Replay selector filtering and fetch evidence pages.

    Returns (page_refs, evidence_pages, route, case_numbers).
    """
    plan = plan_entry["plan"]
    route = plan["route"]
    answer_type = plan_entry["answer_type"]
    case_numbers = plan.get("case_numbers", [])
    target_doc_ids = plan.get("target_doc_ids", [])

    # Get candidate page refs from selector cache
    candidate_refs = [(r[0], r[1]) for r in sel_entry.get("candidate_page_refs", [])]
    if not candidate_refs:
        return [], [], route, case_numbers

    # Apply selector threshold (mirrors pipeline.py logic)
    is_corpus_scan = bool(_CORPUS_SCAN_RE.match(plan_entry["question_text"]))
    selector_threshold = _SELECTOR_SCORE.get((route, answer_type), _SELECTOR_SCORE_DEFAULT)

    if (selector_threshold > 0
            and len(candidate_refs) > _SELECTOR_ACTIVATION
            and not is_corpus_scan):
        score_lookup = _build_selector_lookup(sel_entry)
        if score_lookup:
            filtered = [p for p in candidate_refs if score_lookup.get(p, 10) >= selector_threshold]
            if filtered:
                candidate_refs = filtered
            elif any(v > 0 for v in score_lookup.values()):
                # All below threshold → empty (null answer)
                return [], [], route, case_numbers

    if not candidate_refs:
        return [], [], route, case_numbers

    # Fetch full markdown
    evidence_pages = searcher.get_pages_with_meta(candidate_refs)

    # Attach case_number
    if case_numbers:
        doc_to_case: dict[str, str] = {}
        for cn in case_numbers:
            for did in searcher._case_index.get(cn, []):
                doc_to_case[did] = cn
        for ep in evidence_pages:
            cn = doc_to_case.get(ep.get("doc_id", ""))
            if cn:
                ep["case_number"] = cn

    # Attach selector scores
    score_lookup = _build_selector_lookup(sel_entry)
    for ep in evidence_pages:
        key = (ep.get("doc_id", ""), ep.get("page_number", 0))
        if key in score_lookup:
            ep["score"] = score_lookup[key] / 10.0  # normalize to 0-1

    return candidate_refs, evidence_pages, route, case_numbers


# ---------------------------------------------------------------------------
# Process one question
# ---------------------------------------------------------------------------

def process_one(
    qid: str,
    gold_row: dict,
    plan_entry: dict,
    sel_entry: dict,
    searcher,
    cerebras: CerebrasClient,
) -> dict:
    """Run answer LLM on one question, score against gold."""
    answer_type = gold_row["answer_type"]
    question_text = plan_entry["question_text"]
    plan = plan_entry["plan"]
    route = plan["route"]

    # Short-circuit: adversarial
    if plan.get("answerable") == "general_knowledge_or_off_topic":
        null_val = _null_value(answer_type)
        return _build_result(
            qid, gold_row, question_text, route, null_val, [],
            short_circuit=True, skip_reason="adversarial_short_circuit",
        )

    # Get evidence
    page_refs, evidence_pages, route, case_numbers = get_evidence(
        qid, plan_entry, sel_entry, searcher,
    )

    if not evidence_pages:
        null_val = _null_value(answer_type)
        return _build_result(
            qid, gold_row, question_text, route, null_val, [],
            skip_reason="no_evidence",
        )

    # Call answer LLM
    t0 = time.perf_counter()
    llm_result = cerebras.generate_answer(question_text, answer_type, evidence_pages, route=route)
    llm_ms = int((time.perf_counter() - t0) * 1000)

    raw_answer = llm_result.get("answer")
    answerable = llm_result.get("answerable")
    used_excerpts = llm_result.get("used_excerpts")

    # Coerce + derive citations (mirrors pipeline.py)
    if answerable is False or raw_answer is None:
        coerced = _null_value(answer_type)
        citations = []
    else:
        coerced = PipelineAnswerer._coerce_answer(answer_type, raw_answer, question_text)
        citations_tuples = PipelineAnswerer._citations_from_excerpts(used_excerpts, page_refs)
        citations = [[d, p] for d, p in citations_tuples]

    return _build_result(
        qid, gold_row, question_text, route, coerced, citations,
        llm_result=llm_result, evidence_count=len(evidence_pages),
        llm_ms=llm_ms, answerable_llm=answerable,
    )


def _null_value(answer_type: str):
    if answer_type == "free_text":
        return "There is no information on this question in the provided documents."
    return None


def _build_result(
    qid: str,
    gold_row: dict,
    question_text: str,
    route: str,
    coerced_answer,
    citations: list,
    short_circuit: bool = False,
    skip_reason: str = "",
    llm_result: dict | None = None,
    evidence_count: int = 0,
    llm_ms: int = 0,
    answerable_llm: bool | None = None,
) -> dict:
    answer_type = gold_row["answer_type"]

    # Score det accuracy
    det_correct, det_detail = score_answer(answer_type, gold_row.get("gold_answer"), coerced_answer)

    # Score grounding
    pred_refs = _to_page_refs(citations)
    gold_refs = _gold_to_page_refs(gold_row)
    g_prec, g_rec, g_fb = score_grounding(gold_refs, pred_refs)

    gold_page_count = sum(len(r.page_numbers) for r in gold_refs)

    return {
        "question_id": qid,
        "question_text": question_text,
        "route": route,
        "answer_type": answer_type,
        "bucket": gold_row.get("bucket", ""),
        "answerability": gold_row.get("answerability", "answerable"),
        "gold_answer": gold_row.get("gold_answer"),
        "gold_page_count": gold_page_count,
        "predicted_answer": coerced_answer,
        "raw_llm_answer": llm_result.get("answer") if llm_result else None,
        "predicted_citations": citations,
        "answerable_llm": answerable_llm,
        "answer_correct": det_correct,
        "answer_detail": det_detail,
        "grounding_precision": round(g_prec, 4),
        "grounding_recall": round(g_rec, 4),
        "grounding_f_beta": round(g_fb, 4),
        "evidence_page_count": evidence_count,
        "used_excerpts": llm_result.get("used_excerpts") if llm_result else None,
        "reasoning": (llm_result.get("reasoning", "") if llm_result else "")[:500],
        "input_tokens": llm_result.get("input_tokens", 0) if llm_result else 0,
        "output_tokens": llm_result.get("output_tokens", 0) if llm_result else 0,
        "llm_duration_ms": llm_ms,
        "short_circuit": short_circuit,
        "skip_reason": skip_reason,
    }


# ---------------------------------------------------------------------------
# Thread-local Cerebras client (one per worker thread)
# ---------------------------------------------------------------------------

_THREAD_LOCAL = threading.local()


def _get_thread_cerebras() -> CerebrasClient:
    client = getattr(_THREAD_LOCAL, "cerebras", None)
    if client is None:
        client = CerebrasClient()
        _THREAD_LOCAL.cerebras = client
    return client


# ---------------------------------------------------------------------------
# Mode: --cache-answers
# ---------------------------------------------------------------------------

def _process_work_item(
    item: tuple[str, dict, dict, dict],
    searcher,
) -> dict:
    """Process one question in a worker thread."""
    qid, gold_row, plan_entry, sel_entry = item
    cerebras = _get_thread_cerebras()
    return process_one(qid, gold_row, plan_entry, sel_entry, searcher, cerebras)


def cmd_cache_answers(args):
    tag = args.tag
    out = answers_path(tag)
    workers = args.workers

    gold = load_gold(args.gold)
    plans = load_plans()
    selector = load_selector()

    print(f"Gold: {len(gold)}, Plans: {len(plans)}, Selector: {len(selector)}", file=sys.stderr)

    # Determine which questions to run
    qids = list(gold.keys())
    if args.qids:
        prefixes = [p.strip() for p in args.qids.split(",")]
        qids = [q for q in qids if any(q.startswith(p) for p in prefixes)]
        print(f"Filtered to {len(qids)} questions", file=sys.stderr)

    # Load existing cache (incremental)
    existing: dict[str, dict] = {}
    if out.exists():
        existing = {r["question_id"]: r for r in json.loads(out.read_text())}
        print(f"Existing cache: {len(existing)} entries", file=sys.stderr)

    # Build work items (skip already cached unless --qids forces re-run)
    work_items: list[tuple[str, dict, dict, dict]] = []
    for qid in qids:
        if qid in existing and not args.qids:
            continue
        gold_row = gold.get(qid)
        plan_entry = plans.get(qid)
        sel_entry = selector.get(qid)
        if not gold_row or not plan_entry or not sel_entry:
            continue
        work_items.append((qid, gold_row, plan_entry, sel_entry))

    if not work_items:
        print("Nothing to run (all cached). Use --qids to force re-run.", file=sys.stderr)
        cmd_analyze(args)
        return

    # Init searcher (thread-safe — uses per-thread SQLite connections)
    from agentic_legal_rag.enrichment.client import IsaacusClient
    from agentic_legal_rag.retrieval.cache import CachedIsaacusClient
    from agentic_legal_rag.retrieval.search import HybridSearcher

    db_path = args.db
    if not db_path.exists():
        db_path = Path("retrieval.sqlite3")
    cache_db = CACHE_DIR / "api_cache.sqlite3"
    isaacus = IsaacusClient()
    cached_client = CachedIsaacusClient(isaacus, cache_db)
    searcher = HybridSearcher(db_path, cached_client)

    total_work = len(work_items)
    done_count = 0
    print(f"Running {total_work} questions with {workers} workers", file=sys.stderr)

    def _on_result(result: dict):
        nonlocal done_count
        done_count += 1
        existing[result["question_id"]] = result
        marker = "~" if result["answer_type"] == "free_text" else (
            "+" if result["answer_correct"] else "X"
        )
        print(
            f"  [{done_count}/{total_work}] {result['question_id'][:12]}.. {marker} "
            f"{result['answer_type']:<10s} {result['route']:<10s} "
            f"det={result['answer_detail'][:20]:<20s} "
            f"g={result['grounding_f_beta']:.3f} "
            f"p={result['evidence_page_count']} "
            f"({result['llm_duration_ms']/1000:.1f}s)",
            file=sys.stderr,
        )
        if done_count % 50 == 0:
            _save(out, existing)

    if workers <= 1:
        for item in work_items:
            result = _process_work_item(item, searcher)
            _on_result(result)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_process_work_item, item, searcher): item[0]
                for item in work_items
            }
            for future in concurrent.futures.as_completed(futures):
                qid = futures[future]
                try:
                    result = future.result()
                    _on_result(result)
                except Exception as e:
                    print(f"  ERROR {qid[:12]}.. {e}", file=sys.stderr)

    _save(out, existing)
    print(f"\nCached {done_count} new answers -> {out} (total: {len(existing)})", file=sys.stderr)

    # Auto-analyze
    cmd_analyze(args)


def _save(path: Path, data: dict[str, dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(data.values()), indent=2, default=str))


# ---------------------------------------------------------------------------
# Mode: --analyze
# ---------------------------------------------------------------------------

def cmd_analyze(args):
    tag = args.tag
    path = answers_path(tag)
    if not path.exists():
        raise SystemExit(f"Cache not found: {path}")

    results = json.loads(path.read_text())
    print(f"\nLoaded {len(results)} results from {path.name}", file=sys.stderr)
    _print_analysis(results, tag)


def _print_analysis(results: list[dict], tag: str):
    L: list[str] = []
    L.append("=" * 78)
    L.append(f"ANSWER LLM EVAL — tag: {tag}")
    L.append(f"Questions: {len(results)}")
    L.append("=" * 78)

    # Token stats
    total_in = sum(r.get("input_tokens", 0) for r in results)
    total_out = sum(r.get("output_tokens", 0) for r in results)
    total_ms = sum(r.get("llm_duration_ms", 0) for r in results)
    if total_in:
        L.append(f"Tokens: {total_in:,} in, {total_out:,} out | LLM time: {total_ms/1000:.0f}s")

    # --- Deterministic accuracy ---
    det = [r for r in results if r["answer_type"] != "free_text"]
    det_ok = sum(1 for r in det if r["answer_correct"])
    det_n = len(det)

    L.append("")
    L.append("-" * 78)
    L.append(f"DETERMINISTIC ACCURACY: {det_ok}/{det_n} = {det_ok/det_n:.4f}" if det_n else "DET: N/A")
    L.append("-" * 78)

    # By type
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in det:
        by_type[r["answer_type"]].append(r)
    L.append("  BY TYPE:")
    for t in sorted(by_type):
        items = by_type[t]
        ok = sum(1 for r in items if r["answer_correct"])
        L.append(f"    {t:<12s}  {ok}/{len(items)} = {ok/len(items):.4f}")

    # By route
    by_route: dict[str, list[dict]] = defaultdict(list)
    for r in det:
        by_route[r["route"]].append(r)
    L.append("  BY ROUTE:")
    for rt in sorted(by_route):
        items = by_route[rt]
        ok = sum(1 for r in items if r["answer_correct"])
        L.append(f"    {rt:<12s}  {ok}/{len(items)} = {ok/len(items):.4f}")

    # By (route, type) cell
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in det:
        by_cell[(r["route"], r["answer_type"])].append(r)
    L.append("  BY (ROUTE, TYPE):")
    for (rt, t) in sorted(by_cell):
        items = by_cell[(rt, t)]
        ok = sum(1 for r in items if r["answer_correct"])
        L.append(f"    {rt}/{t:<12s}  {ok}/{len(items)} = {ok/len(items):.4f}")

    # --- Grounding ---
    scored = [r for r in results if r.get("gold_page_count", 0) > 0]

    L.append("")
    L.append("-" * 78)
    if scored:
        mean_fb = sum(r["grounding_f_beta"] for r in scored) / len(scored)
        mean_rec = sum(r["grounding_recall"] for r in scored) / len(scored)
        mean_prec = sum(r["grounding_precision"] for r in scored) / len(scored)
        perfect = sum(1 for r in scored if r["grounding_recall"] > 0.999)
        L.append(f"GROUNDING F-BETA (beta=2.5): {mean_fb:.4f}")
        L.append(f"  Recall:    {mean_rec:.4f}  (perfect: {perfect}/{len(scored)})")
        L.append(f"  Precision: {mean_prec:.4f}")
    else:
        L.append("GROUNDING: N/A")
    L.append("-" * 78)

    # Grounding by type
    gr_by_type: dict[str, list[dict]] = defaultdict(list)
    for r in scored:
        gr_by_type[r["answer_type"]].append(r)
    L.append("  BY TYPE:")
    for t in sorted(gr_by_type):
        items = gr_by_type[t]
        fb = sum(r["grounding_f_beta"] for r in items) / len(items)
        rec = sum(r["grounding_recall"] for r in items) / len(items)
        L.append(f"    {t:<12s}  F={fb:.4f}  R={rec:.4f}  ({len(items)} Qs)")

    # Grounding by route
    gr_by_route: dict[str, list[dict]] = defaultdict(list)
    for r in scored:
        gr_by_route[r["route"]].append(r)
    L.append("  BY ROUTE:")
    for rt in sorted(gr_by_route):
        items = gr_by_route[rt]
        fb = sum(r["grounding_f_beta"] for r in items) / len(items)
        rec = sum(r["grounding_recall"] for r in items) / len(items)
        L.append(f"    {rt:<12s}  F={fb:.4f}  R={rec:.4f}  ({len(items)} Qs)")

    # --- Adversarial ---
    adv = [r for r in results if r.get("gold_page_count", 0) == 0]
    if adv:
        L.append("")
        L.append("-" * 78)
        L.append(f"ADVERSARIAL ({len(adv)} questions)")
        L.append("-" * 78)
        short = sum(1 for r in adv if r.get("short_circuit"))
        llm_unans = sum(1 for r in adv if r.get("answerable_llm") is False)
        correct_null = 0
        for r in adv:
            pred = r["predicted_answer"]
            at = r["answer_type"]
            if at == "free_text":
                if pred and "no information" in str(pred).lower():
                    correct_null += 1
            else:
                if pred is None:
                    correct_null += 1
        L.append(f"  Short-circuited:      {short}/{len(adv)}")
        L.append(f"  LLM answerable=false: {llm_unans}/{len(adv)}")
        L.append(f"  Correct null output:  {correct_null}/{len(adv)}")

        # Adversarial with wrong output
        wrong_adv = [r for r in adv if not (
            (r["answer_type"] == "free_text" and "no information" in str(r.get("predicted_answer", "")).lower())
            or (r["answer_type"] != "free_text" and r["predicted_answer"] is None)
        )]
        if wrong_adv:
            L.append(f"  WRONG ADVERSARIAL ({len(wrong_adv)}):")
            for r in wrong_adv[:10]:
                L.append(f"    {r['question_id'][:12]}.. {r['answer_type']:<10s} pred={str(r['predicted_answer'])[:30]}")

    # --- Free text stats ---
    ft = [r for r in results if r["answer_type"] == "free_text"]
    if ft:
        over280 = sum(1 for r in ft if isinstance(r.get("predicted_answer"), str) and len(r["predicted_answer"]) > 280)
        ft_answerable = [r for r in ft if r.get("gold_page_count", 0) > 0]
        avg_len = 0
        if ft_answerable:
            lengths = [len(str(r.get("predicted_answer", ""))) for r in ft_answerable]
            avg_len = sum(lengths) / len(lengths)
        L.append("")
        L.append(f"FREE TEXT: {len(ft)} total, {over280} over 280 chars, avg length {avg_len:.0f}")

    # --- Wrong deterministic answers ---
    wrong = [r for r in det if not r["answer_correct"]]
    if wrong:
        L.append("")
        L.append("-" * 78)
        L.append(f"WRONG DETERMINISTIC ANSWERS ({len(wrong)})")
        L.append("-" * 78)
        L.append(f"  {'QID':<14s} {'TYPE':<10s} {'ROUTE':<10s} {'GOLD':<22s} {'PRED':<22s} DETAIL")
        for r in sorted(wrong, key=lambda x: (x["answer_type"], x["route"])):
            g = str(r["gold_answer"])[:20]
            p = str(r["predicted_answer"])[:20]
            L.append(f"  {r['question_id'][:12]}.. {r['answer_type']:<10s} {r['route']:<10s} {g:<22s} {p:<22s} {r['answer_detail'][:30]}")

    # --- Grounding failures ---
    gfail = [r for r in scored if r["grounding_recall"] < 0.999]
    if gfail:
        L.append("")
        L.append("-" * 78)
        L.append(f"GROUNDING RECALL < 1.0 ({len(gfail)} questions)")
        L.append("-" * 78)
        L.append(f"  {'QID':<14s} {'TYPE':<10s} {'ROUTE':<10s} GOLD PRED  REC    PREC   F-BETA")
        for r in sorted(gfail, key=lambda x: x["grounding_recall"]):
            pred_ct = len(r.get("predicted_citations", []))
            L.append(
                f"  {r['question_id'][:12]}.. {r['answer_type']:<10s} {r['route']:<10s} "
                f"{r['gold_page_count']:<4d} {pred_ct:<4d}  "
                f"{r['grounding_recall']:.3f}  {r['grounding_precision']:.3f}  {r['grounding_f_beta']:.3f}"
            )

    L.append("=" * 78)
    print("\n".join(L), file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Tune answer LLM")
    parser.add_argument("--cache-answers", action="store_true",
                        help="Run answer LLM on questions, cache results")
    parser.add_argument("--analyze", action="store_true",
                        help="Analyze cached answers")
    parser.add_argument("--tag", default="baseline",
                        help="Cache tag (default: baseline)")
    parser.add_argument("--qids", default="",
                        help="Comma-separated question ID prefixes to (re-)run")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH,
                        help="Gold manifest JSONL (default: warm-up manifest)")
    parser.add_argument("--db", type=Path, default=Path("artifacts/runtime/warmup/retrieval.sqlite3"),
                        help="Retrieval DB path (default: warm-up DB)")
    parser.add_argument("--workers", type=int, default=5,
                        help="Parallel workers for LLM calls (default: 5)")
    args = parser.parse_args()

    if args.cache_answers:
        cmd_cache_answers(args)
    elif args.analyze:
        cmd_analyze(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

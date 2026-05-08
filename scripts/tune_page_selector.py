#!/usr/bin/env python3
"""Tune page selector: cache scores, analyze gold/noise separation, sweep thresholds.

Three-step workflow (mirrors tune_retrieval.py pattern):
  1. --cache-scores   Run page selector on all questions, cache results (LLM calls)
  2. --analyze        Score distribution analysis (no LLM)
  3. --sweep          Threshold sweep per (route, answer_type) (no LLM)

Prompt iteration mode:
  python scripts/tune_page_selector.py --cache-scores --sample 25
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_legal_rag.answering.pipeline import (
    _CORPUS_SCAN_RE,
    _K_DEFAULT as PIPELINE_K_DEFAULT,
    _K_MATRIX as PIPELINE_K_MATRIX,
    _K_PAGES_PER_DOC as PIPELINE_K_PAGES_PER_DOC,
    ROUTE_CASE,
    ROUTE_LAW,
    ROUTE_MULTI_DOC,
    ROUTE_OVERLAP,
    ROUTE_GENERAL,
)
from agentic_legal_rag.retrieval.search import (
    SearchResult,
    _diversify_case_docs,
    rrf_fuse,
)

# Reuse tuner infrastructure (TunableSearcher, precompute, fusion)
from tune_retrieval import (
    TunableSearcher,
    RetrievalConfig,
    precompute_sources,
    fuse_sources,
    score_one,
)

# Page selector
from agentic_legal_rag.answering.page_selector import PageSelector

# ---------------------------------------------------------------------------
# Retrieval replay: produces page_refs identical to pipeline.py
# ---------------------------------------------------------------------------

# Module-level caches (set in main)
_rescue_searcher: TunableSearcher | None = None
_last_page_cache: dict[str, int] | None = None


def replay_retrieval(pc: dict, cfg: RetrievalConfig) -> list[tuple[str, int]]:
    """Replay the pipeline retrieval path for one precomputed question.

    Returns page_refs (list of (doc_id, page_number) tuples) — the exact
    candidate set the pipeline would pass to the page selector.
    """
    plan = pc["plan"]
    route = plan["route"]
    scope_doc_ids = set(plan["target_doc_ids"]) if plan["target_doc_ids"] else None
    case_doc_ids = scope_doc_ids or set()
    is_corpus_scan = bool(_CORPUS_SCAN_RE.match(pc["question_text"]))

    # Step 1: Fuse sources (scoped-only: zero global sources for specified routes)
    raw = pc["raw"]
    if route in cfg.scoped_only_routes and scope_doc_ids:
        raw = {**raw, "fts": [], "section_vec": [], "page_vec": [], "summary_vec": []}
    search_results = fuse_sources(raw, cfg)

    # Step 2: Expansion boost
    if cfg.enable_boost and pc["expansion_best"]:
        existing_boost, novel_boost = cfg.boost_weights(route)
        original_keys = {(r.doc_id, r.page_number): i for i, r in enumerate(search_results)}
        boosted = list(search_results)
        for key, exp_score in pc["expansion_best"].items():
            if key in original_keys:
                idx = original_keys[key]
                boosted[idx] = SearchResult(
                    doc_id=boosted[idx].doc_id, page_number=boosted[idx].page_number,
                    rrf_score=boosted[idx].rrf_score + exp_score * existing_boost,
                    sources=boosted[idx].sources + ["expansion"],
                )
            else:
                boosted.append(SearchResult(
                    doc_id=key[0], page_number=key[1],
                    rrf_score=exp_score * novel_boost, sources=["expansion"],
                ))
        boosted.sort(key=lambda r: r.rrf_score, reverse=True)
        search_results = boosted

    # Step 2b: Target doc rescue (law route only)
    top_n = cfg.corpus_scan_k if is_corpus_scan else cfg.effective_k(
        route, scope_doc_ids, answer_type=pc["answer_type"])
    if cfg.enable_rescue and route == ROUTE_LAW and case_doc_ids:
        from agentic_legal_rag.retrieval.search import rescue_target_doc_pages
        search_results = rescue_target_doc_pages(
            search_results, case_doc_ids, _rescue_searcher,
            pc["question_text"], pc.get("embedding"), top_n,
        )

    # Step 3: Diversity
    if cfg.enable_diversity and case_doc_ids and route in (ROUTE_MULTI_DOC, ROUTE_OVERLAP):
        search_results = _diversify_case_docs(
            search_results, case_doc_ids, top_n, min_per_doc=cfg.diversity_min_per_doc,
        )

    # Step 4: Top-K + dedup
    top_results = search_results[:top_n]
    seen: set[tuple[str, int]] = set()
    page_refs: list[tuple[str, int]] = []
    for r in top_results:
        key = (r.doc_id, r.page_number)
        if key not in seen:
            seen.add(key)
            page_refs.append(key)

    # Step 5: Page injection
    needs_inject = plan.get("needs_title_pages", False) or bool(case_doc_ids)
    if needs_inject and case_doc_ids:
        existing_pages = set(page_refs)
        if cfg.enable_p1_injection:
            for doc_id in case_doc_ids:
                if (doc_id, 1) not in existing_pages:
                    page_refs.append((doc_id, 1))
        if cfg.enable_p2_injection and route in (ROUTE_MULTI_DOC, ROUTE_OVERLAP, ROUTE_LAW):
            if cfg.p2_answer_types is None or pc["answer_type"] in cfg.p2_answer_types:
                for doc_id in case_doc_ids:
                    if (doc_id, 2) not in existing_pages:
                        page_refs.append((doc_id, 2))
    if cfg.enable_last_page_injection and plan.get("needs_last_pages") and case_doc_ids:
        existing_pages = set(page_refs)
        if _last_page_cache is not None:
            for doc_id in case_doc_ids:
                lp = _last_page_cache.get(doc_id)
                if lp and (doc_id, lp) not in existing_pages:
                    page_refs.append((doc_id, lp))

    return page_refs


# ---------------------------------------------------------------------------
# Page metadata fetcher (standalone, no HybridSearcher dependency)
# ---------------------------------------------------------------------------

def fetch_pages_with_meta(
    searcher: TunableSearcher,
    page_refs: list[tuple[str, int]],
    use_summary: bool = False,
) -> list[dict]:
    """Fetch page metadata from DB. Mirrors HybridSearcher.get_pages_with_meta().

    If use_summary=True, also fetches retrieval_summary for use as selector content
    (4.7x fewer tokens than full markdown).
    """
    if not page_refs:
        return []
    placeholders = ",".join(["(?,?)"] * len(page_refs))
    params: list[str | int] = []
    for doc_id, pn in page_refs:
        params.extend([doc_id, pn])

    summary_col = ", p.retrieval_summary" if use_summary else ""
    rows = searcher._q(
        f"""SELECT p.doc_id, p.page_number, p.plain_text, p.markdown,
                   p.doc_type, p.title, tp.total_pages{summary_col}
            FROM pages p
            LEFT JOIN (
                SELECT doc_id, MAX(page_number) AS total_pages
                FROM pages GROUP BY doc_id
            ) tp ON p.doc_id = tp.doc_id
            WHERE (p.doc_id, p.page_number) IN (VALUES {placeholders})""",
        tuple(params),
    )

    lookup = {}
    for r in rows:
        entry = {
            "doc_id": str(r[0]),
            "page_number": int(r[1]),
            "plain_text": str(r[2]),
            "markdown": str(r[3]),
            "doc_type": str(r[4]) if r[4] else None,
            "title": str(r[5]) if r[5] else None,
            "total_pages": int(r[6]) if r[6] else None,
        }
        if use_summary:
            entry["retrieval_summary"] = str(r[7]) if r[7] else ""
        lookup[(str(r[0]), int(r[1]))] = entry

    empty = {"doc_id": "", "page_number": 0, "plain_text": "", "markdown": "",
             "doc_type": None, "title": None, "total_pages": None}
    if use_summary:
        empty["retrieval_summary"] = ""
    return [lookup.get(ref, empty) for ref in page_refs]


# ---------------------------------------------------------------------------
# --cache-scores: Run page selector on all questions
# ---------------------------------------------------------------------------

def _process_one_selector(
    pc: dict,
    searcher: TunableSearcher,
    selector: PageSelector,
    cfg: RetrievalConfig,
    use_summary: bool = False,
) -> dict | None:
    """Score one question with the page selector. Returns cache entry or None."""
    route = pc["plan"]["route"]
    atype = pc["answer_type"]
    focus = pc["plan"].get("question_focus", "")

    # Replay retrieval to get page_refs
    page_refs = replay_retrieval(pc, cfg)
    if not page_refs:
        return None

    # Fetch page metadata
    pages_meta = fetch_pages_with_meta(searcher, page_refs, use_summary=use_summary)

    # Build candidate_pages (same as pipeline._apply_page_selector_to_refs)
    candidate_pages = []
    for idx, meta in enumerate(pages_meta, 1):
        if use_summary:
            content = meta.get("retrieval_summary") or meta.get("markdown") or meta.get("plain_text") or ""
        else:
            content = meta.get("markdown") or meta.get("plain_text") or ""
        candidate_pages.append({
            "index": idx,
            "doc_id": meta.get("doc_id", ""),
            "page_number": meta.get("page_number", 0),
            "doc_type": meta.get("doc_type"),
            "title": meta.get("title"),
            "summary": content,
        })

    # Call page selector with threshold=0 to get raw scores without filtering
    target_doc_ids = pc["plan"].get("target_doc_ids", [])
    t0 = time.perf_counter()
    _selected, idx_scores = selector.select_pages(
        question_text=pc["question_text"],
        answer_type=atype,
        candidate_pages=candidate_pages,
        question_focus=focus,
        route=route,
        target_doc_ids=target_doc_ids,
        threshold=0,
    )
    dur_ms = int((time.perf_counter() - t0) * 1000)

    # Build gold mask
    gold_set = {(p["doc_id"], p["page_number"]) for p in pc["gold_pages"]}
    gold_mask = {}
    for idx, ref in enumerate(page_refs, 1):
        gold_mask[str(idx)] = ref in gold_set

    # Raw scores (denormalize from 0.0-1.0 back to 0-10)
    raw_scores = {}
    for idx, norm_score in idx_scores.items():
        raw_scores[str(idx)] = round(norm_score * 10)

    return {
        "question_id": pc["question_id"],
        "question_text": pc["question_text"],
        "route": route,
        "answer_type": atype,
        "bucket": pc["bucket"],
        "question_focus": focus,
        "num_pages": len(page_refs),
        "candidate_page_refs": [list(ref) for ref in page_refs],
        "selector_scores": raw_scores,
        "gold_pages": [[p["doc_id"], p["page_number"]] for p in pc["gold_pages"]],
        "gold_mask": gold_mask,
        "selector_duration_ms": dur_ms,
    }


def cache_scores(
    precomputed: list[dict],
    searcher: TunableSearcher,
    selector: PageSelector,
    cfg: RetrievalConfig,
    output_path: Path,
    sample: int | None = None,
    workers: int = 1,
    use_summary: bool = False,
):
    """Run page selector on each question, cache scores to JSON."""
    items = precomputed
    if sample and sample < len(items):
        # Stratified sample: pick across route × answer_type cells
        by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for pc in items:
            by_cell[(pc["plan"]["route"], pc["answer_type"])].append(pc)
        sampled: list[dict] = []
        cells = sorted(by_cell.keys())
        per_cell = max(1, sample // len(cells))
        for cell in cells:
            pool = by_cell[cell]
            n = min(per_cell, len(pool))
            sampled.extend(random.sample(pool, n))
        # Fill remaining quota from random pool
        remaining = sample - len(sampled)
        if remaining > 0:
            used_ids = {pc["question_id"] for pc in sampled}
            extras = [pc for pc in items if pc["question_id"] not in used_ids]
            sampled.extend(random.sample(extras, min(remaining, len(extras))))
        items = sampled
        print(f"Sampled {len(items)} questions across {len(cells)} cells")

    if use_summary:
        print("Using retrieval_summary (compact) instead of full markdown")

    results = []
    total_ms = 0
    completed = 0

    if workers > 1:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _process_one_selector, pc, searcher, selector, cfg, use_summary,
                ): (i, pc)
                for i, pc in enumerate(items)
            }
            for future in concurrent.futures.as_completed(futures):
                i, pc = futures[future]
                result = future.result()
                completed += 1
                if result is None:
                    print(f"  [{completed}/{len(items)}] {pc['question_id'][:8]} — 0 pages, skipping")
                    continue
                results.append(result)
                total_ms += result["selector_duration_ms"]
                # Progress
                gold_scores = [result["selector_scores"].get(str(idx), -1)
                               for idx, is_gold in result["gold_mask"].items() if is_gold]
                noise_scores = [result["selector_scores"].get(str(idx), -1)
                                for idx, is_gold in result["gold_mask"].items() if not is_gold]
                gold_str = ",".join(str(s) for s in gold_scores) if gold_scores else "none"
                noise_mean = sum(noise_scores) / len(noise_scores) if noise_scores else 0
                print(f"  [{completed}/{len(items)}] {result['question_id'][:8]} "
                      f"route={result['route']:10s} type={result['answer_type']:10s} "
                      f"pages={result['num_pages']:2d} gold_scores=[{gold_str}] "
                      f"noise_mean={noise_mean:.1f} ({result['selector_duration_ms']}ms)")
    else:
        for i, pc in enumerate(items):
            result = _process_one_selector(pc, searcher, selector, cfg, use_summary)
            completed += 1
            if result is None:
                print(f"  [{completed}/{len(items)}] {pc['question_id'][:8]} — 0 pages, skipping")
                continue
            results.append(result)
            total_ms += result["selector_duration_ms"]
            # Progress
            gold_scores = [result["selector_scores"].get(str(idx), -1)
                           for idx, is_gold in result["gold_mask"].items() if is_gold]
            noise_scores = [result["selector_scores"].get(str(idx), -1)
                            for idx, is_gold in result["gold_mask"].items() if not is_gold]
            gold_str = ",".join(str(s) for s in gold_scores) if gold_scores else "none"
            noise_mean = sum(noise_scores) / len(noise_scores) if noise_scores else 0
            print(f"  [{completed}/{len(items)}] {result['question_id'][:8]} "
                  f"route={result['route']:10s} type={result['answer_type']:10s} "
                  f"pages={result['num_pages']:2d} gold_scores=[{gold_str}] "
                  f"noise_mean={noise_mean:.1f} ({result['selector_duration_ms']}ms)")

    # Write cache
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    avg_ms = total_ms / len(results) if results else 0
    print(f"\nCached {len(results)} questions to {output_path}")
    print(f"Total: {total_ms}ms, avg: {avg_ms:.0f}ms/question")


# ---------------------------------------------------------------------------
# --analyze: Score distribution analysis
# ---------------------------------------------------------------------------

def analyze(scores_path: Path):
    """Analyze gold vs noise score distributions."""
    with open(scores_path) as f:
        all_data = json.load(f)

    # Exclude questions with no gold pages (can't evaluate gold/noise separation)
    data = [e for e in all_data if e["gold_pages"]]
    skipped = len(all_data) - len(data)

    print(f"\n{'='*80}")
    print(f"Page Selector Score Analysis — {len(data)} questions")
    if skipped:
        print(f"  (skipped {skipped} questions with no gold pages)")
    print(f"{'='*80}\n")

    # Aggregate stats
    all_gold_scores: list[int] = []
    all_noise_scores: list[int] = []
    by_cell: dict[tuple[str, str], dict] = defaultdict(lambda: {
        "gold_scores": [], "noise_scores": [], "questions": 0,
        "total_pages": 0, "gold_pages": 0,
    })

    for entry in data:
        route = entry["route"]
        atype = entry["answer_type"]
        cell = (route, atype)
        by_cell[cell]["questions"] += 1

        scores = entry["selector_scores"]
        gold_mask = entry["gold_mask"]

        for idx, is_gold_str in gold_mask.items():
            is_gold = is_gold_str if isinstance(is_gold_str, bool) else is_gold_str == "true"
            score = scores.get(idx, -1)
            if score < 0:
                continue
            by_cell[cell]["total_pages"] += 1
            if is_gold:
                all_gold_scores.append(score)
                by_cell[cell]["gold_scores"].append(score)
                by_cell[cell]["gold_pages"] += 1
            else:
                all_noise_scores.append(score)
                by_cell[cell]["noise_scores"].append(score)

    # Overall stats
    gold_mean = sum(all_gold_scores) / len(all_gold_scores) if all_gold_scores else 0
    noise_mean = sum(all_noise_scores) / len(all_noise_scores) if all_noise_scores else 0
    print(f"Overall: {len(all_gold_scores)} gold pages, {len(all_noise_scores)} noise pages")
    print(f"  Gold mean:  {gold_mean:.1f}/10")
    print(f"  Noise mean: {noise_mean:.1f}/10")
    print(f"  Separation: {gold_mean - noise_mean:.1f}")

    # Score histogram
    print(f"\nScore distribution (gold / noise):")
    print(f"  {'Score':>5}  {'Gold':>6}  {'Noise':>6}  {'Gold%':>6}  {'Noise%':>6}")
    for s in range(11):
        gc = sum(1 for x in all_gold_scores if x == s)
        nc = sum(1 for x in all_noise_scores if x == s)
        gp = gc / len(all_gold_scores) * 100 if all_gold_scores else 0
        np_ = nc / len(all_noise_scores) * 100 if all_noise_scores else 0
        bar_g = "#" * int(gp / 2)
        bar_n = "." * int(np_ / 2)
        print(f"  {s:>5}  {gc:>6}  {nc:>6}  {gp:>5.1f}%  {np_:>5.1f}%  {bar_g}{bar_n}")

    # Threshold sensitivity
    print(f"\nThreshold sensitivity (overall):")
    print(f"  {'Thresh':>6}  {'Gold_kept':>9}  {'Noise_rm':>8}  {'AvgPages':>8}")
    total_qs = len(data)
    for t in range(3, 10):
        gold_kept = sum(1 for s in all_gold_scores if s >= t)
        gold_total = len(all_gold_scores)
        noise_removed = sum(1 for s in all_noise_scores if s < t)
        noise_total = len(all_noise_scores)
        gold_rate = gold_kept / gold_total if gold_total else 1.0
        noise_rate = noise_removed / noise_total if noise_total else 0.0
        # Estimate avg pages after filtering
        avg_pages = 0
        for entry in data:
            kept = sum(1 for idx, s in entry["selector_scores"].items() if int(s) >= t)
            if kept == 0:
                kept = len(entry["selector_scores"])  # fallback
            avg_pages += kept
        avg_pages /= total_qs if total_qs else 1
        print(f"  {t:>6}  {gold_rate:>8.1%}  {noise_rate:>8.1%}  {avg_pages:>8.1f}")

    # Per-cell breakdown
    print(f"\nPer-(route, answer_type) breakdown:")
    print(f"  {'Cell':>25}  {'N':>4}  {'G_mean':>6}  {'N_mean':>6}  {'Sep':>5}  {'G_kept@7':>8}  {'N_rm@7':>6}")
    for cell in sorted(by_cell.keys()):
        info = by_cell[cell]
        gs = info["gold_scores"]
        ns = info["noise_scores"]
        gm = sum(gs) / len(gs) if gs else 0
        nm = sum(ns) / len(ns) if ns else 0
        sep = gm - nm
        gk7 = sum(1 for s in gs if s >= 7) / len(gs) if gs else 1.0
        nr7 = sum(1 for s in ns if s < 7) / len(ns) if ns else 0.0
        cell_str = f"{cell[0]}/{cell[1]}"
        print(f"  {cell_str:>25}  {info['questions']:>4}  {gm:>6.1f}  {nm:>6.1f}  {sep:>5.1f}  {gk7:>7.1%}  {nr7:>6.1%}")

    # Questions where gold pages scored low (potential recall risk)
    print(f"\nGold pages scoring < 7 (recall risk):")
    risk_count = 0
    for entry in data:
        for idx, is_gold in entry["gold_mask"].items():
            is_gold_bool = is_gold if isinstance(is_gold, bool) else is_gold == "true"
            if is_gold_bool:
                score = entry["selector_scores"].get(idx, 10)
                if int(score) < 7:
                    risk_count += 1
                    ref = entry["candidate_page_refs"][int(idx) - 1]
                    print(f"  {entry['question_id'][:8]} {entry['route']:>10s}/{entry['answer_type']:>10s} "
                          f"page={ref[0][:8]}:p{ref[1]} score={score}")
    if risk_count == 0:
        print("  None — all gold pages score >= 7")
    print(f"  Total: {risk_count} gold pages at risk")


# ---------------------------------------------------------------------------
# --sweep: Threshold optimization per (route, answer_type)
# ---------------------------------------------------------------------------

def sweep(scores_path: Path, plans_path: Path | None = None):
    """Sweep score thresholds per (route, answer_type). Pure F-beta optimization."""
    with open(scores_path) as f:
        all_data = json.load(f)

    # Load plans to identify off-topic short-circuits
    off_topic_ids: set[str] = set()
    if plans_path and plans_path.exists():
        with open(plans_path) as f:
            for p in json.load(f):
                if p.get("plan", {}).get("answerable") == "general_knowledge_or_off_topic":
                    off_topic_ids.add(p["question_id"])

    # Split: skip off-topic (planner short-circuits), separate no-gold adversarial
    gold_data = []
    adversarial_data = []
    skipped = 0
    for entry in all_data:
        if entry["question_id"] in off_topic_ids:
            skipped += 1
        elif entry["gold_pages"]:
            gold_data.append(entry)
        else:
            adversarial_data.append(entry)

    data = gold_data  # main sweep on gold questions only

    # Group by cell
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for entry in data:
        by_cell[(entry["route"], entry["answer_type"])].append(entry)

    score_values = [3, 4, 5, 6, 7, 8, 9]

    print(f"\n{'='*80}")
    print(f"Page Selector Score Threshold Sweep — {len(data)} gold + {len(adversarial_data)} adversarial")
    if skipped:
        print(f"  (skipped {skipped} off-topic short-circuits)")
    print(f"{'='*80}\n")

    # Baseline: no selector (all pages passed through)
    baseline_results = []
    for entry in data:
        gold_pages = [{"doc_id": p[0], "page_number": p[1]} for p in entry["gold_pages"]]
        page_refs = [tuple(r) for r in entry["candidate_page_refs"]]
        baseline_results.append(score_one(gold_pages, page_refs))
    baseline_fbeta = sum(r["f_beta"] for r in baseline_results) / len(baseline_results)
    baseline_precision = sum(r["precision"] for r in baseline_results) / len(baseline_results)
    baseline_recall = sum(r["recall"] for r in baseline_results) / len(baseline_results)
    baseline_perfect = sum(1 for r in baseline_results if r["recall"] >= 1.0 - 1e-9)
    baseline_pages = sum(r["retrieved_count"] for r in baseline_results) / len(baseline_results)
    print(f"Baseline (no selector): F-beta={baseline_fbeta:.4f}  Recall={baseline_recall:.4f}  "
          f"Precision={baseline_precision:.4f}  Perfect={baseline_perfect}/{len(data)}  "
          f"AvgPages={baseline_pages:.1f}\n")

    # Per-cell sweep — score threshold only, pure F-beta optimization
    best_score_thresh: dict[tuple[str, str], int] = {}
    best_overall_results: list[dict] = []

    _SMALL_CELL_THRESHOLD = 5
    _SMALL_CELL_DEFAULT = 4  # safe generic threshold for small cells

    # Separate small cells (N < _SMALL_CELL_THRESHOLD) — use generic default
    small_cell_entries: list[dict] = []
    for cell in sorted(by_cell.keys()):
        entries = by_cell[cell]
        if len(entries) < _SMALL_CELL_THRESHOLD:
            best_score_thresh[cell] = _SMALL_CELL_DEFAULT
            for entry in entries:
                gold_pages = [{"doc_id": p[0], "page_number": p[1]} for p in entry["gold_pages"]]
                all_refs = [tuple(r) for r in entry["candidate_page_refs"]]
                kept = []
                for idx_str, score in entry["selector_scores"].items():
                    if int(score) >= _SMALL_CELL_DEFAULT:
                        idx = int(idx_str) - 1
                        if 0 <= idx < len(all_refs):
                            kept.append(all_refs[idx])
                if not kept:
                    kept = all_refs
                best_overall_results.append(score_one(gold_pages, kept))
                small_cell_entries.append(entry)
            print(f"  {cell[0]:>10s}/{cell[1]:>10s}  N={len(entries):>3}  "
                  f"score={_SMALL_CELL_DEFAULT} (small cell, generic default)")

    # Sweep large cells
    for cell in sorted(by_cell.keys()):
        entries = by_cell[cell]
        n = len(entries)
        if n < _SMALL_CELL_THRESHOLD:
            continue  # already handled above

        # Compute baseline for this cell
        cell_baseline = []
        for entry in entries:
            gold_pages = [{"doc_id": p[0], "page_number": p[1]} for p in entry["gold_pages"]]
            page_refs = [tuple(r) for r in entry["candidate_page_refs"]]
            cell_baseline.append(score_one(gold_pages, page_refs))
        cell_baseline_fbeta = sum(r["f_beta"] for r in cell_baseline) / n

        # Sweep score thresholds — always apply selector, pure F-beta
        best_t = 0  # default: no filtering (baseline)
        best_fbeta = cell_baseline_fbeta
        best_results = cell_baseline

        for score_t in score_values:
            cell_results = []
            for entry in entries:
                gold_pages = [{"doc_id": p[0], "page_number": p[1]} for p in entry["gold_pages"]]
                all_refs = [tuple(r) for r in entry["candidate_page_refs"]]

                # Apply selector: keep pages scoring >= score_t
                # No fallback — if all pages cut, score_one gets empty list
                # (F-beta=0). This penalizes thresholds that are too aggressive.
                kept = []
                for idx_str, score in entry["selector_scores"].items():
                    if int(score) >= score_t:
                        idx = int(idx_str) - 1
                        if 0 <= idx < len(all_refs):
                            kept.append(all_refs[idx])

                cell_results.append(score_one(gold_pages, kept))

            cell_fbeta = sum(r["f_beta"] for r in cell_results) / n

            # Pure F-beta optimization — no recall constraint
            if cell_fbeta > best_fbeta:
                best_t = score_t
                best_fbeta = cell_fbeta
                best_results = cell_results

        best_score_thresh[cell] = best_t
        best_overall_results.extend(best_results)

        best_perfect = sum(1 for r in best_results if r["recall"] >= 1.0 - 1e-9)
        best_recall = sum(r["recall"] for r in best_results) / n
        best_precision = sum(r["precision"] for r in best_results) / n
        best_pages = sum(r["retrieved_count"] for r in best_results) / n
        delta = best_fbeta - cell_baseline_fbeta
        print(f"  {cell[0]:>10s}/{cell[1]:>10s}  N={n:>3}  "
              f"score={best_t}  "
              f"F={best_fbeta:.4f} ({delta:+.4f})  "
              f"R={best_recall:.4f}  P={best_precision:.4f}  "
              f"Perfect={best_perfect}/{n}  AvgPages={best_pages:.1f}")

    # Overall summary with best thresholds
    if best_overall_results:
        total_fbeta = sum(r["f_beta"] for r in best_overall_results) / len(best_overall_results)
        total_recall = sum(r["recall"] for r in best_overall_results) / len(best_overall_results)
        total_precision = sum(r["precision"] for r in best_overall_results) / len(best_overall_results)
        total_perfect = sum(1 for r in best_overall_results if r["recall"] >= 1.0 - 1e-9)
        total_pages = sum(r["retrieved_count"] for r in best_overall_results) / len(best_overall_results)
        print(f"\nWith optimal per-cell score thresholds:")
        print(f"  F-beta={total_fbeta:.4f}  Recall={total_recall:.4f}  "
              f"Precision={total_precision:.4f}  Perfect={total_perfect}/{len(best_overall_results)}  "
              f"AvgPages={total_pages:.1f}")
        print(f"  Delta vs baseline: F-beta={total_fbeta - baseline_fbeta:+.4f}  "
              f"Precision={total_precision - baseline_precision:+.4f}")

    # Conservative variant: drop all thresholds by 1 (safety margin for LLM variance)
    conservative_thresh = {c: max(t - 1, 0) for c, t in best_score_thresh.items()}
    cons_results = []
    for entry in data:
        cell = (entry["route"], entry["answer_type"])
        t = conservative_thresh.get(cell, 0)
        gold_pages = [{"doc_id": p[0], "page_number": p[1]} for p in entry["gold_pages"]]
        all_refs = [tuple(r) for r in entry["candidate_page_refs"]]
        if t == 0:
            cons_results.append(score_one(gold_pages, all_refs))
        else:
            kept = []
            for idx_str, score in entry["selector_scores"].items():
                if int(score) >= t:
                    idx = int(idx_str) - 1
                    if 0 <= idx < len(all_refs):
                        kept.append(all_refs[idx])
            cons_results.append(score_one(gold_pages, kept))
    cons_fbeta = sum(r["f_beta"] for r in cons_results) / len(cons_results)
    cons_recall = sum(r["recall"] for r in cons_results) / len(cons_results)
    cons_precision = sum(r["precision"] for r in cons_results) / len(cons_results)
    cons_perfect = sum(1 for r in cons_results if r["recall"] >= 1.0 - 1e-9)
    cons_pages = sum(r["retrieved_count"] for r in cons_results) / len(cons_results)
    print(f"\nConservative (all thresholds -1):")
    print(f"  F-beta={cons_fbeta:.4f}  Recall={cons_recall:.4f}  "
          f"Precision={cons_precision:.4f}  Perfect={cons_perfect}/{len(cons_results)}  "
          f"AvgPages={cons_pages:.1f}")
    print(f"  Delta vs optimal: F-beta={cons_fbeta - total_fbeta:+.4f}  "
          f"Recall={cons_recall - total_recall:+.4f}  "
          f"Precision={cons_precision - total_precision:+.4f}")

    # Gold fallback audit — which gold questions have ALL pages below their threshold?
    gold_fallback_count = 0
    for entry in data:
        cell = (entry["route"], entry["answer_type"])
        t = best_score_thresh.get(cell, 0)
        if t == 0:
            continue  # no filtering → no fallback possible
        scores = entry["selector_scores"]
        if scores and all(int(s) < t for s in scores.values()):
            gold_fallback_count += 1
            ref_str = f"{entry['question_id'][:8]} {cell[0]:>10s}/{cell[1]:>10s} t={t} pages={len(scores)} max={max(int(s) for s in scores.values())}"
            print(f"  WARNING: gold question all-below-threshold: {ref_str}")
    if gold_fallback_count == 0:
        print(f"\nGold fallback audit: CLEAN — no gold questions have all pages below threshold")
    else:
        print(f"\nGold fallback audit: {gold_fallback_count} gold questions would get 0 pages (null answer)")

    # Paste-ready matrix
    route_names = {
        "case": "ROUTE_CASE", "law": "ROUTE_LAW", "multi_doc": "ROUTE_MULTI_DOC",
        "overlap": "ROUTE_OVERLAP", "general": "ROUTE_GENERAL",
    }
    small_cells_set = {(e["route"], e["answer_type"]) for e in small_cell_entries}
    print(f"\nPaste-ready _SELECTOR_SCORE for pipeline.py (default={_SMALL_CELL_DEFAULT} for small/unseen):")
    # Tuned cells (best_t > 0)
    for cell in sorted(best_score_thresh.keys()):
        if cell in small_cells_set:
            continue
        if best_score_thresh[cell] > 0:
            rn = route_names.get(cell[0], f'"{cell[0]}"')
            print(f'    ({rn}, "{cell[1]}"): {best_score_thresh[cell]},')
    # Cells where sweep found no benefit — explicitly 0 so default doesn't override
    skip_cells = [c for c in sorted(best_score_thresh.keys())
                  if c not in small_cells_set and best_score_thresh[c] == 0]
    if skip_cells:
        print(f"    # Sweep found no benefit — explicitly 0 (skip selector)")
        for cell in skip_cells:
            rn = route_names.get(cell[0], f'"{cell[0]}"')
            print(f'    ({rn}, "{cell[1]}"): 0,')
    if small_cells_set:
        print(f"  # Small cells (N<{_SMALL_CELL_THRESHOLD}) use _SELECTOR_SCORE_DEFAULT={_SMALL_CELL_DEFAULT}: "
              + ", ".join(f"{c[0]}/{c[1]}" for c in sorted(small_cells_set)))

    # Adversarial / no-gold analysis — apply actual sweep thresholds (no fallback)
    if adversarial_data:
        print(f"\n{'='*80}")
        print(f"Adversarial / No-Gold Questions — {len(adversarial_data)} questions")
        print(f"  (applying per-cell thresholds from sweep — 0 pages kept = correct rejection)")
        print(f"{'='*80}\n")

        print(f"  {'QID':>8s}  {'Route':>10s}  {'Type':>10s}  {'Pages':>5s}  {'Thresh':>6s}  {'Kept':>4s}  {'Cut%':>5s}")
        total_before = 0
        total_after = 0
        fully_rejected = 0
        for entry in adversarial_data:
            cell = (entry["route"], entry["answer_type"])
            thresh = best_score_thresh.get(cell, 0)
            scores = {idx: int(s) for idx, s in entry["selector_scores"].items()}
            n_before = len(scores)
            n_kept = sum(1 for s in scores.values() if s >= thresh) if thresh > 0 else n_before
            cut_pct = ((n_before - n_kept) / n_before * 100) if n_before else 0
            total_before += n_before
            total_after += n_kept
            if n_kept == 0:
                fully_rejected += 1
            status = "null" if n_kept == 0 else ("skip" if thresh == 0 else "")
            print(f"  {entry['question_id'][:8]}  {entry['route']:>10s}  "
                  f"{entry['answer_type']:>10s}  {n_before:>5d}  {thresh:>6d}  "
                  f"{n_kept:>4d}  {cut_pct:>4.0f}%  {status}")

        avg_before = total_before / len(adversarial_data) if adversarial_data else 0
        avg_after = total_after / len(adversarial_data) if adversarial_data else 0
        overall_cut = (1 - total_after / total_before) * 100 if total_before else 0
        no_thresh = sum(1 for e in adversarial_data if best_score_thresh.get((e["route"], e["answer_type"]), 0) == 0)
        print(f"\n  Summary: {fully_rejected}/{len(adversarial_data)} fully rejected (null answer)")
        print(f"  {no_thresh}/{len(adversarial_data)} have no threshold (cell not tuned, selector skipped)")
        print(f"  Avg pages: {avg_before:.1f} → {avg_after:.1f} ({overall_cut:.0f}% cut)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Tune page selector thresholds")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cache/plans.json"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/runtime/warmup/retrieval.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/cache/selector_scores.json"))

    parser.add_argument("--cache-scores", action="store_true", help="Run page selector and cache scores")
    parser.add_argument("--analyze", action="store_true", help="Analyze score distributions")
    parser.add_argument("--sweep", action="store_true", help="Sweep thresholds per cell")
    parser.add_argument("--full", action="store_true", help="Cache + analyze + sweep")

    parser.add_argument("--sample", type=int, default=None, help="Sample N questions for prompt iteration")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--beta", type=float, default=5.0, help="F-beta parameter (default 5.0, matches tune_retrieval)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers for cache-scores (default: 1)")
    parser.add_argument("--use-summary", action="store_true", help="Use retrieval_summary instead of full markdown for selector")

    args = parser.parse_args()

    # Load .env for API keys
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    if args.full:
        args.cache_scores = True
        args.analyze = True
        args.sweep = True

    if not (args.cache_scores or args.analyze or args.sweep):
        parser.print_help()
        return

    random.seed(args.seed)

    # Sync beta with tune_retrieval's score_one
    import tune_retrieval
    tune_retrieval._TUNE_BETA = args.beta
    if args.beta != 2.5:
        print(f"Using beta={args.beta} (recall weight = {args.beta**2:.1f}x precision)")

    if args.cache_scores:
        print("Loading cached plans...", end=" ", flush=True)
        with open(args.cache) as f:
            cached = json.load(f)
        print(f"{len(cached)} questions")

        print("Opening DB + precomputing sources...", end=" ", flush=True)
        searcher = TunableSearcher(args.db)
        cfg = RetrievalConfig()

        # Set module-level caches for rescue + last page injection
        global _rescue_searcher, _last_page_cache
        rows = searcher._q("SELECT doc_id, MAX(page_number) FROM pages GROUP BY doc_id")
        _last_page_cache = {str(r[0]): int(r[1]) for r in rows}
        _rescue_searcher = searcher

        # precompute_sources skips empty gold_pages — precompute ALL 900
        has_gold = [e for e in cached if e["gold_pages"]]
        no_gold = [e for e in cached if not e["gold_pages"]]
        precomputed = precompute_sources(has_gold, searcher, cfg)
        for entry in no_gold:
            plan = entry["plan"]
            scope_doc_ids = set(plan["target_doc_ids"]) if plan["target_doc_ids"] else None
            raw = searcher.search_raw(
                entry["question_text"], entry["embedding"], cfg, scope_doc_ids=scope_doc_ids,
            )
            expansion_best: dict[tuple[str, int], float] = {}
            for sub_q in plan.get("decomposition", []) + plan.get("expansion", []):
                for r in searcher.search_fts_and_lookups(sub_q, cfg, top_k=50):
                    key = (r.doc_id, r.page_number)
                    if key not in expansion_best or r.rrf_score > expansion_best[key]:
                        expansion_best[key] = r.rrf_score
            precomputed.append({
                "raw": raw, "expansion_best": expansion_best, "plan": plan,
                "gold_pages": [], "question_id": entry["question_id"],
                "question_text": entry["question_text"],
                "answer_type": entry["answer_type"], "bucket": entry["bucket"],
                "embedding": entry["embedding"],
            })
        print(f"{len(precomputed)} total ({len(has_gold)} with gold, {len(no_gold)} no gold)")

        # Init page selector
        selector = PageSelector()
        print(f"Page selector: model={selector._model}, threshold={selector._threshold}\n")

        cache_scores(precomputed, searcher, selector, cfg, args.output,
                     sample=args.sample, workers=args.workers, use_summary=args.use_summary)
        searcher.close()

    if args.analyze:
        analyze(args.output)

    if args.sweep:
        sweep(args.output, plans_path=args.cache)


if __name__ == "__main__":
    main()

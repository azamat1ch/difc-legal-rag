#!/usr/bin/env python3
"""Cache SearchPlanner plans + query embeddings for all questions.

Run once, then use tune_retrieval.py to iterate on weights without LLM calls.

Usage:
    python scripts/cache_plans.py --phase warmup
    python scripts/cache_plans.py --phase final --gold path/to/private_final_manifest.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_legal_rag.config import load_config
from agentic_legal_rag.questions import load_questions
from agentic_legal_rag.retrieval.cache import CachedIsaacusClient
from agentic_legal_rag.enrichment.client import IsaacusClient
from agentic_legal_rag.retrieval.search_planner import SearchPlanner
from agentic_legal_rag.retrieval.search import HybridSearcher
from agentic_legal_rag.eval.loader import load_gold_manifest


_THREAD_LOCAL = threading.local()


def _gold_pages_for_row(gold_row) -> list[dict]:
    gold_pages: list[dict] = []
    if gold_row.gold_primary_pages:
        for pg in gold_row.gold_primary_pages:
            for pn in pg.page_numbers:
                gold_pages.append({"doc_id": pg.doc_id, "page_number": pn})
    return gold_pages


def _get_thread_planner(case_index: dict[str, list[str]], db_path: str) -> SearchPlanner:
    planner = getattr(_THREAD_LOCAL, "planner", None)
    if planner is None:
        planner = SearchPlanner(case_index=case_index, db_path=db_path)
        _THREAD_LOCAL.planner = planner
    return planner


def _process_one(
    index: int,
    total: int,
    gold_row,
    q,
    *,
    case_index: dict[str, list[str]],
    db_path: str,
    cached_client: CachedIsaacusClient,
) -> tuple[int, dict]:
    planner = _get_thread_planner(case_index, db_path)
    plan = planner.plan(q.text, q.answer_type)
    embedding = cached_client.embed_query(q.text)

    entry = {
        "question_id": q.question_id,
        "question_text": q.text,
        "answer_type": q.answer_type,
        "bucket": gold_row.bucket,
        "gold_pages": _gold_pages_for_row(gold_row),
        "plan": {
            "route": plan.route,
            "case_numbers": plan.case_numbers,
            "law_references": plan.law_references,
            "target_doc_ids": plan.target_doc_ids,
            "primary_query": plan.primary_query,
            "decomposition": plan.decomposition,
            "expansion": plan.expansion,
            "negative_fact": plan.negative_fact,
            "needs_title_pages": plan.needs_title_pages,
            "answerable": plan.answerable,
            "question_focus": plan.question_focus,
            "needs_last_pages": plan.needs_last_pages,
        },
        "embedding": embedding,
    }
    print(f"  [{index + 1}/{total}] {q.question_id[:8]} route={plan.route}", file=sys.stderr)
    return index, entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/cache/plans.json"))
    parser.add_argument("--gold", type=Path, default=Path("data/processed/labels/warmup_gold_manifest.jsonl"))
    parser.add_argument("--phase", default="warmup")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers for plan caching (default: 1)")
    args = parser.parse_args()

    config = load_config(args.phase)
    questions = load_questions(config.questions_path)
    gold_rows = load_gold_manifest(args.gold)

    retrieval_db = config.working_dir / "retrieval.sqlite3"
    cache_path = Path("artifacts/cache/api_cache.sqlite3")
    isaacus_client = IsaacusClient()
    cached_client = CachedIsaacusClient(isaacus_client, cache_path)
    searcher = HybridSearcher(retrieval_db, cached_client)

    q_by_id = {q.question_id: q for q in questions}
    work_items = [
        (i, gold_row, q_by_id.get(gold_row.question_id))
        for i, gold_row in enumerate(gold_rows)
    ]
    work_items = [(i, gold_row, q) for i, gold_row, q in work_items if q is not None]

    total = len(work_items)
    cached_by_index: dict[int, dict] = {}

    if args.workers <= 1:
        for i, gold_row, q in work_items:
            idx, entry = _process_one(
                i, total, gold_row, q,
                case_index=searcher._case_index,
                db_path=str(retrieval_db),
                cached_client=cached_client,
            )
            cached_by_index[idx] = entry
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    _process_one,
                    i,
                    total,
                    gold_row,
                    q,
                    case_index=searcher._case_index,
                    db_path=str(retrieval_db),
                    cached_client=cached_client,
                ): i
                for i, gold_row, q in work_items
            }
            for future in concurrent.futures.as_completed(futures):
                idx, entry = future.result()
                cached_by_index[idx] = entry

    cached = [cached_by_index[i] for i, _, _ in work_items if i in cached_by_index]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cached, indent=2))
    print(f"\nCached {len(cached)} plans+embeddings to {args.output}", file=sys.stderr)
    print(f"Cache stats: {cached_client.hits} embed hits, {cached_client.misses} API calls", file=sys.stderr)

    searcher.close()
    cached_client.close()


if __name__ == "__main__":
    main()

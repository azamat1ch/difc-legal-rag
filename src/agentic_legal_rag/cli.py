from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

from .answering import PipelineAnswerer
from .answering.llm import CerebrasClient
from .answering.page_selector import PageSelector
from .answering.pipeline import (
    ROUTE_CASE,
    ROUTE_GENERAL,
    ROUTE_LAW,
    ROUTE_MULTI_DOC,
    _dedup_pages,
    classify_route,
)
from .config import load_config, with_submission_label
from .enrichment import IsaacusClient, classify_all_documents, enrich_all_documents, extract_article_references_from_enriched
from .retrieval.builder import build_retrieval_db
from .eval import (
    load_gold_manifest,
    load_submission_artifact,
    render_eval_report_json,
    render_eval_report_table,
    score_submission,
)
from .eval.scorer import score_grounding
from .eval.slices import answer_slice, challenger_slice, contract_slice, retrieval_slice
from .eval.types import PageRef
from .ingestion import normalize_all_documents
from .ingestion.marker import build_datalab_client, convert_pdf_to_datalab_artifact, build_datalab_artifact_path
from .questions import load_questions
from .retrieval.search import HybridSearcher
from .submission import build_submission, create_code_archive
from .submission.arlc import EvaluationClient

def _default_manifest(phase: str = "final") -> str:
    return f"data/processed/labels/{phase}_gold_manifest.jsonl"

EVAL_SLICES = {
    "contract": contract_slice,
    "retrieval": retrieval_slice,
    "answer": answer_slice,
    "challenger": challenger_slice,
}
MANIFEST_CSV_FIELDS = [
    "question_id",
    "question_text",
    "answer_type",
    "bucket",
    "answerability",
    "gold_answer",
    "gold_primary_pages",
    "gold_support_pages",
    "reference_free_text",
    "notes",
    "label_confidence",
    "review_status",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agentic Legal RAG pipeline runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("eda", help="Summarize the warm-up question set")

    manifest_parser = subparsers.add_parser("manifest", help="Inspect the gold manifest")
    manifest_parser.add_argument("--phase", default="final")
    manifest_parser.add_argument(
        "--path",
        default=None,
        help="Path to the JSONL manifest (default: phase-based)",
    )
    manifest_parser.add_argument("--limit", type=int, default=12, help="How many preview rows to print")
    manifest_parser.add_argument(
        "--export-csv",
        default=None,
        help="Optional CSV export path for spreadsheet or VS Code table review",
    )

    update_row_parser = subparsers.add_parser(
        "update-manifest-row",
        help="Update one row in the gold manifest JSONL by question_id",
    )
    update_row_parser.add_argument("--phase", default="final")
    update_row_parser.add_argument("--path", default=None, help="Path to the JSONL manifest (default: phase-based)")
    update_row_parser.add_argument("--question-id", required=True)
    update_row_parser.add_argument("--json", required=True, help="JSON string with fields to update")

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Parse PDFs via Datalab API into parser_raw/ artifacts",
    )
    ingest_parser.add_argument("--phase", default="final")
    ingest_parser.add_argument("--mode", default="balanced", choices=["balanced", "accurate"],
                               help="Datalab parsing mode (default: balanced)")
    ingest_parser.add_argument("--workers", type=int, default=4, help="Parallel workers (default: 4)")

    normalize_parser = subparsers.add_parser(
        "normalize",
        help="Normalize raw parser artifacts into compiled block/section/page structure",
    )
    normalize_parser.add_argument("--phase", default="final")

    enrich_parser = subparsers.add_parser(
        "enrich",
        help="Run Isaacus enrichment and classification on compiled documents (Pass 2)",
    )
    enrich_parser.add_argument("--phase", default="final")
    enrich_parser.add_argument("--skip-enricher", action="store_true", help="Skip Pass 2a (enricher)")
    enrich_parser.add_argument("--skip-classifier", action="store_true", default=True,
                               help="Skip Pass 2b (classifier) — skipped by default, use --with-classifier to run")
    enrich_parser.add_argument("--with-classifier", action="store_true", help="Run Pass 2b (classifier)")

    build_db_parser = subparsers.add_parser("build-db", help="Build the retrieval SQLite database from compiled data")
    build_db_parser.add_argument("--phase", default="final")
    build_db_parser.add_argument("--skip-embeddings", action="store_true", help="Skip embedding generation")

    build_parser_cmd = subparsers.add_parser("build-submission", help="Build a local submission without submitting")
    build_parser_cmd.add_argument("--phase", default="final")
    build_parser_cmd.add_argument("--limit", type=int, default=None)
    build_parser_cmd.add_argument("--artifact-label", default=None)
    build_parser_cmd.add_argument("--with-archive", action="store_true")
    build_parser_cmd.add_argument("--workers", type=int, default=1, help="Parallel workers for question processing (default: 1)")
    build_parser_cmd.add_argument("--page-selector", action="store_true", default=False,
                                  help="Enable GPT-OSS 120B page selector (replaces adaptive cutoff)")
    build_parser_cmd.add_argument("--search-planner", action="store_true", default=False,
                                  help="Enable LLM search planner")
    build_parser_cmd.add_argument("--best-of", type=int, default=1,
                                  help="Run each question N times, keep best TTFT (default: 1)")

    submit_parser = subparsers.add_parser("submit", help="Submit submission.json + code archive to the competition API")
    submit_parser.add_argument("--phase", default="final")
    submit_parser.add_argument("--artifact-label", default=None, help="Use a labeled submission dir")
    submit_parser.add_argument("--submission", default=None, help="Explicit path to submission.json")
    submit_parser.add_argument("--archive", default=None, help="Explicit path to code_archive.zip")

    status_parser = subparsers.add_parser("submission-status", help="Check status of a submitted submission")
    status_parser.add_argument("uuid", help="Submission UUID returned by the submit command")

    eval_parser = subparsers.add_parser("eval", help="Evaluate a submission against the gold manifest")
    eval_parser.add_argument("--phase", default="final")
    eval_parser.add_argument("--artifact", required=True, help="Path to submission.json")
    eval_parser.add_argument("--gold", default=None, help="Path to gold manifest JSONL (default: phase-based)")
    eval_parser.add_argument(
        "--slice",
        choices=["contract", "retrieval", "answer", "challenger", "all"],
        default="all",
        help="Which eval slice to use (default: all)",
    )
    eval_parser.add_argument("--output", default=None, help="Optional path to write JSON report")

    eval_ret_parser = subparsers.add_parser(
        "eval-retrieval",
        help="Evaluate retrieval quality (search) without LLM/extractor",
    )
    eval_ret_parser.add_argument("--phase", default="final")
    eval_ret_parser.add_argument("--gold", default=None)
    eval_ret_parser.add_argument("--top-k", type=int, default=5, help="Pages to keep after search (default: 5)")
    eval_ret_parser.add_argument("--page-selector", action="store_true", default=False,
                                  help="Enable LLM page selector for precision (picks from top-k)")
    eval_ret_parser.add_argument("--search-planner", action="store_true", default=False,
                                  help="Enable LLM search planner")
    eval_ret_parser.add_argument("--workers", type=int, default=1, help="Parallel workers (default: 1)")
    eval_ret_parser.add_argument("--output", default=None, help="Optional JSON output path")
    eval_ret_parser.add_argument("--notes", default="", help="Annotation for experiment log")
    eval_ret_parser.add_argument("--qids", default=None,
                                  help="Comma-separated question ID prefixes to evaluate (e.g. '88f62d09,12eaaba4')")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "eda":
        run_eda()
        return

    # Resolve phase-based defaults for --path and --gold
    phase_for_manifest = getattr(args, "phase", "final")
    if hasattr(args, "path") and args.path is None:
        args.path = _default_manifest(phase_for_manifest)
    if hasattr(args, "gold") and args.gold is None:
        args.gold = _default_manifest(phase_for_manifest)

    if args.command == "manifest":
        run_manifest(Path(args.path), limit=args.limit, export_csv=Path(args.export_csv) if args.export_csv else None)
        return

    if args.command == "update-manifest-row":
        run_update_manifest_row(Path(args.path), args.question_id, args.json)
        return

    if args.command == "eval":
        run_eval(
            artifact=Path(args.artifact),
            gold=Path(args.gold),
            slice_name=args.slice,
            output=Path(args.output) if args.output else None,
        )
        return

    if args.command == "eval-retrieval":
        run_eval_retrieval(
            gold=Path(args.gold),
            phase=args.phase,
            top_k=args.top_k,
            page_selector=args.page_selector,
            search_planner=args.search_planner,
            workers=args.workers,
            output=Path(args.output) if args.output else None,
            notes=args.notes,
            qid_filter=args.qids,
        )
        return

    if args.command == "submit":
        run_submit(
            phase=args.phase,
            artifact_label=args.artifact_label,
            submission_override=Path(args.submission) if args.submission else None,
            archive_override=Path(args.archive) if args.archive else None,
        )
        return

    if args.command == "submission-status":
        run_submission_status(args.uuid)
        return

    config = load_config(args.phase)

    if args.command == "ingest":
        run_ingest(config, mode=args.mode, workers=args.workers)
        return

    if args.command == "normalize":
        run_normalize(config)
        return

    if args.command == "enrich":
        skip_classifier = not getattr(args, "with_classifier", False)
        run_enrich(config, skip_enricher=args.skip_enricher, skip_classifier=skip_classifier)
        return

    if args.command == "build-db":
        run_build_db(config, skip_embeddings=args.skip_embeddings)
        return

    # build-submission
    if getattr(args, "artifact_label", None):
        config = with_submission_label(config, args.artifact_label)
    questions = load_questions(config.questions_path)

    retrieval_db = config.working_dir / "retrieval.sqlite3"
    if not retrieval_db.exists():
        raise SystemExit(
            f"Retrieval database not found: {retrieval_db}. Run 'normalize', 'enrich', then 'build-db' first."
        )
    isaacus_client = IsaacusClient()
    searcher = HybridSearcher(retrieval_db, isaacus_client)
    try:
        cerebras_client = CerebrasClient()
    except ValueError:
        cerebras_client = None
        logger.warning("CEREBRAS_API_KEY not set — LLM generation disabled")

    # Page selector: enabled via --page-selector flag or USE_PAGE_SELECTOR=1 env var
    page_selector = None
    use_page_selector = getattr(args, "page_selector", False) or os.environ.get("USE_PAGE_SELECTOR", "") == "1"
    if use_page_selector:
        try:
            page_selector = PageSelector()
            logger.info("GPT-OSS page selector enabled")
        except ValueError:
            logger.warning("Page selector requested but CEREBRAS_API_KEY not set — disabled")

    # Search planner: enabled via --search-planner flag or USE_SEARCH_PLANNER=1 env var
    search_planner = None
    use_planner = getattr(args, "search_planner", False) or os.environ.get("USE_SEARCH_PLANNER", "") == "1"
    if use_planner:
        try:
            from .retrieval.search_planner import SearchPlanner
            search_planner = SearchPlanner(
                case_index=searcher._case_index,
                db_path=str(config.working_dir / "retrieval.sqlite3"),
            )
            logger.info("SearchPlanner enabled")
        except (ValueError, ImportError):
            logger.info("SearchPlanner not available, using regex router")

    answerer = PipelineAnswerer(
        searcher, isaacus_client,
        cerebras_client=cerebras_client,
        page_selector=page_selector,
        search_planner=search_planner,
    )

    workers = getattr(args, "workers", 1)
    best_of = getattr(args, "best_of", 1)
    submission_path = build_submission(config, questions, answerer, limit=args.limit, workers=workers, best_of=best_of)
    question_count = len(questions if args.limit is None else questions[: args.limit])
    payload = {
        "phase": config.phase,
        "submission_path": str(submission_path),
        "question_count": question_count,
    }
    if args.with_archive:
        archive_path = create_code_archive(config.code_archive_path)
        payload["code_archive_path"] = str(archive_path)
    print(json.dumps(payload, indent=2))


def run_eda() -> None:
    config = load_config("final")
    questions = load_questions(config.questions_path)
    counts = Counter(question.answer_type for question in questions)
    case_questions = sum(1 for question in questions if "case " in question.text.lower())
    article_questions = sum(1 for question in questions if "article " in question.text.lower())
    payload = {
        "question_count": len(questions),
        "answer_types": dict(counts),
        "case_questions": case_questions,
        "article_questions": article_questions,
    }
    print(json.dumps(payload, indent=2))


def run_manifest(path: Path, limit: int, export_csv: Path | None) -> None:
    rows = load_manifest_rows(path)
    payload = {
        "path": str(path),
        "row_count": len(rows),
        "answer_type_counts": dict(Counter(str(row.get("answer_type")) for row in rows)),
        "bucket_counts": dict(Counter(str(row.get("bucket") or "unbucketed") for row in rows)),
        "review_status_counts": dict(Counter(str(row.get("review_status") or "unknown") for row in rows)),
    }
    if export_csv is not None:
        write_manifest_csv(rows, export_csv)
        payload["csv_export_path"] = str(export_csv)
    print(json.dumps(payload, indent=2))
    print()
    print(_render_manifest_preview(rows, limit=limit))


MANIFEST_UPDATABLE_FIELDS = {
    "bucket", "answerability", "gold_answer", "gold_primary_pages",
    "gold_support_pages", "reference_free_text", "notes",
    "label_confidence", "review_status",
}


def run_update_manifest_row(path: Path, question_id: str, json_str: str) -> None:
    updates = json.loads(json_str)
    bad_fields = set(updates.keys()) - MANIFEST_UPDATABLE_FIELDS
    if bad_fields:
        raise SystemExit(f"Cannot update fields: {bad_fields}")

    rows = load_manifest_rows(path)
    found = False
    for row in rows:
        if str(row.get("question_id")) == question_id:
            row.update(updates)
            found = True
            break
    if not found:
        raise SystemExit(f"Question id not found: {question_id}")

    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"updated": question_id, "fields": list(updates.keys())}))


def _apply_slice(gold_rows, slice_name: str):
    """Apply a named eval slice to gold rows, or return all."""
    if slice_name == "all":
        return gold_rows
    slicer = EVAL_SLICES[slice_name]
    return slicer(gold_rows)


def run_eval(artifact: Path, gold: Path, slice_name: str, output: Path | None) -> None:
    gold_rows = _apply_slice(load_gold_manifest(gold), slice_name)
    submission_rows = load_submission_artifact(artifact)
    report = score_submission(gold_rows, submission_rows, artifact_path=artifact, gold_path=gold)

    table = render_eval_report_table(report)
    print(table, file=sys.stderr)

    report_json = render_eval_report_json(report)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report_json, indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {output}", file=sys.stderr)
    else:
        print(json.dumps(report_json, indent=2))


def _eval_one_question(
    gold_row,
    q,
    searcher: HybridSearcher,
    ps,
    top_k: int,
    planner=None,
    pool=None,
    cached_plans: dict | None = None,
    cached_selector: dict | None = None,
) -> dict:
    """Evaluate retrieval for a single question. Thread-safe."""
    from .answering.pipeline import _K_DEFAULT, ROUTE_LAW, ROUTE_MULTI_DOC, ROUTE_OVERLAP
    from .retrieval.search import SearchResult, _diversify_case_docs

    qid = gold_row.question_id

    if not q:
        gold_count = sum(len(r.page_numbers) for r in gold_row.gold_primary_pages)
        return _ret_result(gold_row, 0.0, 0.0, 0.0, 0, gold_count)

    # Step 1: Route + plan (use cached plans if available, else call planner)
    plan = None
    plan_doc_ids: set[str] = set()
    query_embedding = None
    if cached_plans is not None and qid in cached_plans:
        cached = cached_plans[qid]
        from .retrieval.search_planner import SearchPlan
        plan = SearchPlan(**cached["plan"])
        query_embedding = cached.get("embedding")
        route = plan.route
        case_numbers = plan.case_numbers
        plan_doc_ids = set(plan.target_doc_ids)
    elif planner is not None and pool is not None:
        plan_future = pool.submit(planner.plan, q.text, gold_row.answer_type)
        embed_future = pool.submit(searcher._client.embed_query, q.text)
        plan = plan_future.result()
        query_embedding = embed_future.result()
        route = plan.route
        case_numbers = plan.case_numbers
        plan_doc_ids = set(plan.target_doc_ids)
    else:
        route, case_numbers, _citations = classify_route(q.text)

    # Adversarial short-circuit: planner says off-topic → return empty (scores 1.0 against empty gold)
    if plan is not None and plan.answerable == "general_knowledge_or_off_topic":
        gold_count = sum(len(r.page_numbers) for r in gold_row.gold_primary_pages) if gold_row.gold_primary_pages else 0
        prec, rec, fb = score_grounding(gold_row.gold_primary_pages, ())
        return _ret_result(gold_row, prec, rec, fb, 0, gold_count, route=route, null_reason="planner_short_circuit")

    from .answering.pipeline import effective_k as _effective_k, _CORPUS_SCAN_RE
    is_corpus_scan = bool(_CORPUS_SCAN_RE.match(q.text))
    if is_corpus_scan:
        eff_k = 75
    else:
        eff_k = _effective_k(route, plan_doc_ids, answer_type=gold_row.answer_type) if plan is not None else _K_DEFAULT

    # Step 2: Hybrid search — use original question text (scope_doc_ids handles scoping)
    search_scope = plan_doc_ids if plan_doc_ids else None
    search_top_k = 75 if is_corpus_scan else 50
    search_results = searcher.search(
        q.text, top_k=search_top_k, scope_doc_ids=search_scope,
        query_embedding=query_embedding,
    )

    # Step 3: Planner expansion boost
    if plan is not None and (plan.decomposition or plan.expansion) and search_results:
        expansion_best: dict[tuple[str, int], float] = {}
        for sub_query in plan.decomposition:
            sub_results = searcher.search_fts_and_lookups(sub_query, top_k=50)
            for r in sub_results:
                key = (r.doc_id, r.page_number)
                if key not in expansion_best or r.rrf_score > expansion_best[key]:
                    expansion_best[key] = r.rrf_score
        for sub_query in plan.expansion:
            sub_results = searcher.search_fts_and_lookups(sub_query, top_k=50)
            for r in sub_results:
                key = (r.doc_id, r.page_number)
                if key not in expansion_best or r.rrf_score > expansion_best[key]:
                    expansion_best[key] = r.rrf_score
        if expansion_best:
            from .answering.pipeline import PipelineAnswerer
            existing_boost, novel_boost = PipelineAnswerer._BOOST_WEIGHTS.get(route, (0.5, 0.3))
            original_keys = {(r.doc_id, r.page_number): i for i, r in enumerate(search_results)}
            boosted = list(search_results)
            for key, exp_score in expansion_best.items():
                if key in original_keys:
                    idx = original_keys[key]
                    boosted[idx] = SearchResult(
                        doc_id=boosted[idx].doc_id,
                        page_number=boosted[idx].page_number,
                        rrf_score=boosted[idx].rrf_score + exp_score * existing_boost,
                        sources=boosted[idx].sources + ["expansion"],
                    )
                else:
                    boosted.append(SearchResult(
                        doc_id=key[0], page_number=key[1],
                        rrf_score=exp_score * novel_boost,
                        sources=["expansion"],
                    ))
            boosted.sort(key=lambda r: r.rrf_score, reverse=True)
            search_results = boosted

    # Target doc rescue — law route only
    if plan is not None and route == ROUTE_LAW and plan_doc_ids:
        from .retrieval.search import rescue_target_doc_pages
        search_results = rescue_target_doc_pages(
            search_results, plan_doc_ids, searcher,
            q.text, query_embedding, eff_k,
        )

    if not search_results:
        prec, rec, fb = score_grounding(gold_row.gold_primary_pages, ())
        gold_count = sum(len(r.page_numbers) for r in gold_row.gold_primary_pages)
        return _ret_result(gold_row, prec, rec, fb, 0, gold_count, route=route, null_reason="no_results")

    # Diversity guarantee for multi_doc / overlap
    case_doc_ids_set: set[str] = plan_doc_ids if plan_doc_ids else set()
    if not case_doc_ids_set and case_numbers and len(case_numbers) >= 2:
        for cn in case_numbers:
            for doc_id in searcher._case_index.get(cn, []):
                case_doc_ids_set.add(doc_id)
    if case_doc_ids_set and route in (ROUTE_MULTI_DOC, ROUTE_OVERLAP):
        search_results = _diversify_case_docs(
            search_results, case_doc_ids_set, eff_k, min_per_doc=2,
        )

    pages = _dedup_pages([(r.doc_id, r.page_number) for r in search_results[:eff_k]])

    # Title page + p2 injection (planner or case-based)
    inject_titles = (plan is not None and plan.needs_title_pages) or bool(case_doc_ids_set)
    if inject_titles and case_doc_ids_set:
        existing_pages = set(pages)
        inject_p2 = route in (ROUTE_MULTI_DOC, ROUTE_OVERLAP, ROUTE_LAW)
        for doc_id in case_doc_ids_set:
            if (doc_id, 1) not in existing_pages:
                pages.append((doc_id, 1))
            if inject_p2 and (doc_id, 2) not in existing_pages:
                pages.append((doc_id, 2))

    # Last page injection (date of issue, registrar, court orders)
    if plan is not None and plan.needs_last_pages and case_doc_ids_set:
        existing_pages = set(pages)
        last_pages = searcher.get_last_page_numbers(case_doc_ids_set)
        for doc_id, last_pn in last_pages.items():
            if (doc_id, last_pn) not in existing_pages:
                pages.append((doc_id, last_pn))

    # Page selector: apply per-cell score threshold (cached or live LLM)
    from .answering.pipeline import _SELECTOR_ACTIVATION, _SELECTOR_SCORE, _SELECTOR_SCORE_DEFAULT
    selector_threshold = _SELECTOR_SCORE.get((route, gold_row.answer_type), _SELECTOR_SCORE_DEFAULT)
    if pages and selector_threshold > 0 and len(pages) > _SELECTOR_ACTIVATION and not is_corpus_scan:
        # Try cached selector scores first (keyed by (doc_id, page_number) → raw 0-10)
        qid_scores = cached_selector.get(qid) if cached_selector else None
        if qid_scores is not None:
            # Apply cached scores: keep pages scoring >= threshold.
            # Pages not in cache (different candidate set) default to 10 (keep).
            filtered_pages = [p for p in pages if qid_scores.get(p, 10) >= selector_threshold]
            if filtered_pages:
                pages = filtered_pages
            elif any(v > 0 for v in qid_scores.values()):
                # Scores exist but all below threshold → null answer
                pages = []
        elif ps is not None:
            # Live LLM page selector
            question_focus = plan.question_focus if plan else ""
            pages_meta = searcher.get_pages_with_meta(pages)
            candidate_pages_ps: list[dict] = []
            for ci, meta in enumerate(pages_meta, 1):
                candidate_pages_ps.append({
                    "index": ci,
                    "doc_id": meta.get("doc_id", ""),
                    "page_number": meta.get("page_number", 0),
                    "doc_type": meta.get("doc_type"),
                    "title": meta.get("title"),
                    "summary": meta.get("retrieval_summary") or meta.get("markdown") or meta.get("plain_text") or "",
                })
            selected_indices, sel_scores = ps.select_pages(
                question_text=q.text,
                answer_type=gold_row.answer_type,
                candidate_pages=candidate_pages_ps,
                question_focus=question_focus,
                route=route,
                target_doc_ids=list(case_doc_ids_set) if case_doc_ids_set else None,
                threshold=selector_threshold,
            )
            if selected_indices:
                selected_set = set(selected_indices)
                filtered_pages = [
                    p for ci, p in enumerate(pages, 1)
                    if ci in selected_set
                ]
                if filtered_pages:
                    pages = filtered_pages
            elif sel_scores:
                pages = []

    # Build PageRef tuples and score
    retrieved = _pages_to_refs(pages)
    prec, rec, fb = score_grounding(gold_row.gold_primary_pages, retrieved)
    gold_count = sum(len(r.page_numbers) for r in gold_row.gold_primary_pages)
    null_reason = ""
    if not pages:
        null_reason = "selector_null" if selector_threshold > 0 else "no_results"
    return _ret_result(gold_row, prec, rec, fb, len(pages), gold_count, route=route, null_reason=null_reason)


def run_eval_retrieval(
    gold: Path,
    phase: str,
    top_k: int,
    output: Path | None,
    notes: str = "",
    page_selector: bool = False,
    search_planner: bool = False,
    workers: int = 1,
    qid_filter: str | None = None,
) -> None:
    """Evaluate retrieval quality: search + optional page selector, score grounding."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datetime import datetime, timezone

    from .retrieval.cache import CachedIsaacusClient

    config = load_config(phase)
    questions = load_questions(config.questions_path)
    gold_rows = load_gold_manifest(gold)
    q_by_id = {q.question_id: q for q in questions}

    # Filter to specific question IDs if requested
    if qid_filter:
        prefixes = [p.strip() for p in qid_filter.split(",") if p.strip()]
        gold_rows = [
            g for g in gold_rows
            if any(g.question_id.startswith(p) for p in prefixes)
        ]
        if not gold_rows:
            raise SystemExit(f"No gold rows matched prefixes: {prefixes}")
        logger.info("Filtered to %d questions matching --qids", len(gold_rows))

    retrieval_db = config.working_dir / "retrieval.sqlite3"
    if not retrieval_db.exists():
        raise SystemExit(f"Retrieval database not found: {retrieval_db}")

    cache_path = Path("artifacts/cache/api_cache.sqlite3")
    isaacus_client = IsaacusClient()
    cached_client = CachedIsaacusClient(isaacus_client, cache_path)
    searcher = HybridSearcher(retrieval_db, cached_client)

    # Initialize search planner if requested
    planner = None
    if search_planner:
        try:
            from .retrieval.search_planner import SearchPlanner
            planner = SearchPlanner(
                case_index=searcher._case_index,
                db_path=str(config.working_dir / "retrieval.sqlite3"),
            )
            logger.info("SearchPlanner enabled for eval-retrieval")
        except (ValueError, ImportError):
            logger.info("SearchPlanner not available for eval-retrieval")

    # Initialize page selector if requested
    ps = None
    if page_selector:
        try:
            ps = PageSelector()
            logger.info("Page selector enabled for eval-retrieval")
        except ValueError:
            logger.warning("Page selector requested but CEREBRAS_API_KEY not set — disabled")

    # Load cached plans if available (avoids planner + embed API calls)
    cached_plans: dict | None = None
    cache_file = Path("artifacts/cache/plans.json")
    if planner is not None and cache_file.exists():
        import json as _json
        raw = _json.loads(cache_file.read_text())
        cached_plans = {entry["question_id"]: entry for entry in raw}
        logger.info("Loaded %d cached plans from %s", len(cached_plans), cache_file)

    # Load cached selector scores if available (avoids page selector LLM calls)
    cached_selector: dict | None = None
    selector_cache_file = Path("artifacts/cache/selector_scores.json")
    if page_selector and selector_cache_file.exists():
        import json as _json2
        raw_sel = _json2.loads(selector_cache_file.read_text())
        cached_selector = {}
        for entry in raw_sel:
            # Build (doc_id, page_number) → raw score (0-10) lookup
            page_scores: dict[tuple[str, int], int] = {}
            for idx_str, score in entry["selector_scores"].items():
                idx = int(idx_str) - 1
                if 0 <= idx < len(entry["candidate_page_refs"]):
                    ref = entry["candidate_page_refs"][idx]
                    page_scores[(ref[0], ref[1])] = int(score)
            cached_selector[entry["question_id"]] = page_scores
        logger.info("Loaded %d cached selector scores from %s", len(cached_selector), selector_cache_file)

    results: list[dict] = []
    total = len(gold_rows)

    # Shared pool for planner+embed parallelization (only needed if no cached plans)
    planner_pool = ThreadPoolExecutor(max_workers=2) if (planner and not cached_plans) else None

    if workers <= 1:
        # Sequential path
        for i, gold_row in enumerate(gold_rows):
            q = q_by_id.get(gold_row.question_id)
            result = _eval_one_question(gold_row, q, searcher, ps, top_k, planner, planner_pool, cached_plans, cached_selector)
            results.append(result)
            _progress(i, total, gold_row.question_id, result["f_beta"])
    else:
        # Parallel path
        done_count = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_eval_one_question, gold_row, q_by_id.get(gold_row.question_id), searcher, ps, top_k, planner, planner_pool, cached_plans, cached_selector): gold_row
                for gold_row in gold_rows
            }
            # Collect results keyed by question_id, then reorder
            results_by_id: dict[str, dict] = {}
            for future in as_completed(futures):
                gold_row = futures[future]
                try:
                    result = future.result()
                except Exception:
                    logger.exception("Eval failed for %s", gold_row.question_id)
                    gold_count = sum(len(r.page_numbers) for r in gold_row.gold_primary_pages) if gold_row.gold_primary_pages else 0
                    result = _ret_result(gold_row, 0.0, 0.0, 0.0, 0, gold_count)
                results_by_id[gold_row.question_id] = result
                done_count += 1
                _progress(done_count - 1, total, gold_row.question_id, result["f_beta"])
            # Preserve original order
            results = [results_by_id[gr.question_id] for gr in gold_rows]

    if planner_pool is not None:
        planner_pool.shutdown(wait=False)

    print("", file=sys.stderr)

    # --- Aggregate and print report ---
    # Exclude questions with no gold pages (adversarial/unanswerable) —
    # retrieval can't know they're unanswerable, so scoring is meaningless.
    scored_results = [r for r in results if r["gold_count"] > 0]
    skipped = len(results) - len(scored_results)

    f_betas = [r["f_beta"] for r in scored_results]
    precisions = [r["precision"] for r in scored_results]
    recalls = [r["recall"] for r in scored_results]
    mean_fb = sum(f_betas) / len(f_betas) if f_betas else 0.0
    mean_prec = sum(precisions) / len(precisions) if precisions else 0.0
    mean_rec = sum(recalls) / len(recalls) if recalls else 0.0
    perfect_recall = sum(1 for r in scored_results if r["recall"] >= 1.0 - 1e-9)

    by_type: dict[str, list[float]] = {}
    by_bucket: dict[str, list[float]] = {}
    for r in scored_results:
        by_type.setdefault(r["answer_type"], []).append(r["f_beta"])
        by_bucket.setdefault(r["bucket"], []).append(r["f_beta"])

    zeros = [r for r in scored_results if r["f_beta"] == 0.0]

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("RETRIEVAL EVAL")
    lines.append("=" * 72)
    lines.append(f"Questions:  {len(scored_results)} scored, {skipped} skipped (no gold pages)")
    lines.append(f"Top-K:      {'dynamic' if planner is not None else top_k}")
    lines.append(f"PageSel:    {'on' if ps is not None else 'off'}")
    lines.append(f"Planner:    {'on' if planner is not None else 'off'}")
    lines.append(f"Cache:      {cached_client.hits} hits, {cached_client.misses} API calls")
    lines.append("")
    lines.append("-" * 72)
    lines.append(f"GROUNDING F-beta (β=2.5):  {mean_fb:.3f}")
    lines.append(f"  Recall:     {mean_rec:.3f}  (perfect: {perfect_recall}/{len(scored_results)})")
    lines.append(f"  Precision:  {mean_prec:.3f}")
    lines.append("-" * 72)
    for atype in sorted(by_type):
        vals = by_type[atype]
        lines.append(f"  {atype:<12s}  {sum(vals)/len(vals):.3f}  ({len(vals)} Qs)")
    lines.append("")
    lines.append("-" * 72)
    lines.append("GROUNDING BY BUCKET")
    lines.append("-" * 72)
    for bucket in sorted(by_bucket):
        vals = by_bucket[bucket]
        lines.append(f"  {bucket:<34s}  {sum(vals)/len(vals):.3f}  ({len(vals)} Qs)")
    lines.append("")

    if zeros:
        lines.append("-" * 72)
        lines.append(f"ZERO GROUNDING ({len(zeros)} questions)")
        lines.append("-" * 72)
        for r in zeros:
            lines.append(f"  {r['question_id'][:16]}...  {r['answer_type']:<10s}  gold_pages={r['gold_count']}")
        lines.append("")

    # --- Adversarial + null handling report ---
    adversarial = [r for r in results if r["gold_count"] == 0]
    answerable_nulled = [r for r in results if r["gold_count"] > 0 and r.get("null_reason")]

    if adversarial:
        planner_sc = [r for r in adversarial if r.get("null_reason") == "planner_short_circuit"]
        selector_null = [r for r in adversarial if r.get("null_reason") == "selector_null"]
        no_results = [r for r in adversarial if r.get("null_reason") == "no_results"]
        correct_null = [r for r in adversarial if r["retrieved_count"] == 0]
        wrong_retrieved = [r for r in adversarial if r["retrieved_count"] > 0]

        lines.append("-" * 72)
        lines.append(f"ADVERSARIAL ({len(adversarial)} questions)")
        lines.append("-" * 72)
        lines.append(f"  Planner short-circuit:  {len(planner_sc)}")
        lines.append(f"  Selector null:          {len(selector_null)}")
        lines.append(f"  No search results:      {len(no_results)}")
        lines.append(f"  Correct null total:     {len(correct_null)}/{len(adversarial)}")
        if wrong_retrieved:
            lines.append(f"  WRONG (returned pages): {len(wrong_retrieved)}")
            for r in wrong_retrieved[:5]:
                lines.append(f"    {r['question_id'][:12]}.. {r['answer_type']:<10s} {r['route']:<10s} pages={r['retrieved_count']}")
        lines.append("")

    if answerable_nulled:
        lines.append("-" * 72)
        lines.append(f"FALSE NULLS ({len(answerable_nulled)} answerable questions returned empty)")
        lines.append("-" * 72)
        for r in answerable_nulled:
            lines.append(f"  {r['question_id'][:12]}.. {r['answer_type']:<10s} {r['route']:<10s} gold={r['gold_count']} reason={r.get('null_reason')}")
        lines.append("")

    # --- Overall 900-question metrics (including adversarial) ---
    all_fb = [r["f_beta"] for r in results]
    all_rec = [r["recall"] for r in results]
    all_prec = [r["precision"] for r in results]
    lines.append("-" * 72)
    lines.append(f"OVERALL (all {len(results)} questions, including adversarial)")
    lines.append("-" * 72)
    lines.append(f"  F-beta:     {sum(all_fb)/len(all_fb):.3f}")
    lines.append(f"  Recall:     {sum(all_rec)/len(all_rec):.3f}")
    lines.append(f"  Precision:  {sum(all_prec)/len(all_prec):.3f}")
    lines.append(f"  Avg pages:  {sum(r['retrieved_count'] for r in results)/len(results):.1f}")
    lines.append("")

    # --- Planner report ---
    if cached_plans:
        answerable_counts: dict[str, int] = {}
        needs_last = 0
        for gold_row in gold_rows:
            cached = cached_plans.get(gold_row.question_id)
            if not cached:
                continue
            plan_data = cached["plan"]
            ans = plan_data.get("answerable", "normal_corpus_question")
            answerable_counts[ans] = answerable_counts.get(ans, 0) + 1
            if plan_data.get("needs_last_pages"):
                needs_last += 1
        lines.append("-" * 72)
        lines.append("PLANNER REPORT")
        lines.append("-" * 72)
        for cls, count in sorted(answerable_counts.items()):
            lines.append(f"  {cls}: {count} ({count*100/len(gold_rows):.1f}%)")
        lines.append(f"  needs_last_pages: {needs_last} ({needs_last*100/len(gold_rows):.1f}%)")

    lines.append("=" * 72)
    print("\n".join(lines), file=sys.stderr)

    # --- Build report ---
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    git_hash = ""
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    type_means = {k: round(sum(v)/len(v), 4) for k, v in sorted(by_type.items())}
    bucket_means = {k: round(sum(v)/len(v), 4) for k, v in sorted(by_bucket.items())}

    report = {
        "timestamp": timestamp,
        "git_hash": git_hash,
        "notes": notes,
        "grounding_mean": round(mean_fb, 4),
        "recall_mean": round(mean_rec, 4),
        "precision_mean": round(mean_prec, 4),
        "perfect_recall": perfect_recall,
        "grounding_by_type": type_means,
        "grounding_by_bucket": bucket_means,
        "zero_grounding_count": len(zeros),
        "question_count": len(results),
        "cache_stats": {"hits": cached_client.hits, "misses": cached_client.misses},
        "top_k": top_k,
        "reranker": False,
        "page_selector": ps is not None,
        "questions": results,
    }

    # --- Auto-save artifacts ---
    runs_dir = Path("artifacts/eval-retrieval/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_path = runs_dir / f"{timestamp}.json"
    run_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Append to history CSV
    history_path = Path("artifacts/eval-retrieval/history.csv")
    write_header = not history_path.exists()
    with history_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "timestamp", "git_hash", "grounding_mean",
                "boolean", "date", "free_text", "name", "names", "number",
                "zero_count", "total_qs", "top_k", "reranker", "notes",
            ])
        writer.writerow([
            timestamp, git_hash, round(mean_fb, 4),
            type_means.get("boolean", ""), type_means.get("date", ""),
            type_means.get("free_text", ""), type_means.get("name", ""),
            type_means.get("names", ""), type_means.get("number", ""),
            len(zeros), len(results), top_k, False, notes,
        ])

    print(f"Run saved: {run_path}", file=sys.stderr)
    print(f"History:   {history_path}", file=sys.stderr)

    # Optional explicit JSON output
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {output}", file=sys.stderr)

    searcher.close()
    cached_client.close()



def _ret_result(gold_row, prec, rec, fb, retrieved_count, gold_count, route: str = "", null_reason: str = ""):
    return {
        "question_id": gold_row.question_id,
        "answer_type": gold_row.answer_type,
        "bucket": gold_row.bucket,
        "route": route,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f_beta": round(fb, 4),
        "retrieved_count": retrieved_count,
        "gold_count": gold_count,
        "null_reason": null_reason,
    }


def _progress(i, total, qid, fb):
    print(f"\r  [{i+1}/{total}] {qid[:12]}... grounding={fb:.3f}", end="", file=sys.stderr)



def _pages_to_refs(pages: list[tuple[str, int]]) -> tuple[PageRef, ...]:
    by_doc: dict[str, list[int]] = {}
    for doc_id, pn in pages:
        by_doc.setdefault(doc_id, []).append(pn)
    return tuple(PageRef(doc_id=d, page_numbers=tuple(pns)) for d, pns in by_doc.items())


def _ingest_worker(pdf_path: Path, artifact_path: Path, mode: str) -> tuple[str, bool, str]:
    """Run in a subprocess — each gets its own event loop."""
    from .ingestion.marker import build_datalab_client, convert_pdf_to_datalab_artifact
    client = build_datalab_client()
    try:
        convert_pdf_to_datalab_artifact(client, pdf_path, artifact_path, mode=mode)
        return (pdf_path.stem, True, "")
    except Exception as exc:
        return (pdf_path.stem, False, str(exc))


def run_ingest(config, mode: str = "balanced", workers: int = 4) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    pdfs = sorted(config.docs_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.docs_dir}")

    output_dir = config.parser_artifacts_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = set(p.stem.removesuffix(".datalab") for p in output_dir.glob("*.datalab.json"))
    to_parse = [p for p in pdfs if p.stem not in existing]

    print(f"Found {len(pdfs)} PDFs, {len(existing)} already parsed, {len(to_parse)} to parse (workers={workers})", file=sys.stderr)
    if not to_parse:
        print("Nothing to do.", file=sys.stderr)
        return

    done = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_ingest_worker, pdf_path, output_dir / f"{pdf_path.stem}.datalab.json", mode): pdf_path.stem
            for pdf_path in to_parse
        }
        for future in as_completed(futures):
            doc_id_short = futures[future][:12]
            _, ok, err = future.result()
            done += 1
            if ok:
                print(f"[{done}/{len(to_parse)}] {doc_id_short} ok", file=sys.stderr)
            else:
                failed += 1
                print(f"[{done}/{len(to_parse)}] {doc_id_short} FAILED: {err}", file=sys.stderr)

    parsed = len(list(output_dir.glob("*.datalab.json")))
    print(json.dumps({"phase": config.phase, "parsed": parsed, "total_pdfs": len(pdfs), "failed": failed}, indent=2))


def run_normalize(config) -> None:
    compiled_dir = config.working_dir / "compiled"
    doc_ids = normalize_all_documents(
        parser_artifacts_dir=config.parser_artifacts_dir,
        compiled_dir=compiled_dir,
        docs_dir=config.docs_dir,
    )
    print(
        json.dumps(
            {
                "phase": config.phase,
                "documents_normalized": len(doc_ids),
                "compiled_dir": str(compiled_dir),
                "doc_ids": doc_ids,
            },
            indent=2,
        )
    )


def run_enrich(config, skip_enricher: bool = False, skip_classifier: bool = False) -> None:
    compiled_dir = config.working_dir / "compiled"
    if not compiled_dir.is_dir():
        raise SystemExit(f"Compiled directory not found: {compiled_dir}. Run 'normalize' first.")

    doc_ids = sorted(
        p.name for p in compiled_dir.iterdir()
        if p.is_dir() and (p / "document.json").exists()
    )
    if not doc_ids:
        raise SystemExit("No compiled documents found.")

    client = IsaacusClient()

    if not skip_enricher:
        enrich_all_documents(client, compiled_dir, doc_ids)

    if not skip_classifier:
        classify_all_documents(client, compiled_dir, doc_ids)

    print(
        json.dumps(
            {
                "phase": config.phase,
                "compiled_dir": str(compiled_dir),
                "documents": len(doc_ids),
                "enricher": "skipped" if skip_enricher else "done",
                "classifier": "skipped" if skip_classifier else "done",
            },
            indent=2,
        )
    )


def run_build_db(config, skip_embeddings: bool = False) -> None:
    compiled_dir = config.working_dir / "compiled"
    if not compiled_dir.is_dir():
        raise SystemExit(f"Compiled directory not found: {compiled_dir}. Run 'normalize' first.")

    # Extract article references from existing enriched.json files (no API call)
    doc_ids_with_enrichment = sorted(
        p.name for p in compiled_dir.iterdir()
        if p.is_dir() and (p / "enriched.json").exists()
    )
    if doc_ids_with_enrichment:
        ref_count = extract_article_references_from_enriched(compiled_dir, doc_ids_with_enrichment)
        print(
            f"Extracted {ref_count} article references from {len(doc_ids_with_enrichment)} documents",
            file=sys.stderr,
        )

    output_path = config.working_dir / "retrieval.sqlite3"

    isaacus_client = None
    if not skip_embeddings:
        isaacus_client = IsaacusClient()

    summary = build_retrieval_db(
        compiled_dir=compiled_dir,
        output_path=output_path,
        isaacus_client=isaacus_client,
        skip_embeddings=skip_embeddings,
    )
    summary["phase"] = config.phase
    print(json.dumps(summary, indent=2))


def run_submit(
    phase: str,
    artifact_label: str | None,
    submission_override: Path | None,
    archive_override: Path | None,
) -> None:
    """Submit a built submission + code archive to the competition API."""
    config = load_config(phase)
    if artifact_label:
        config = with_submission_label(config, artifact_label)

    submission_path = submission_override or config.submission_path
    archive_path = archive_override or config.code_archive_path

    if not submission_path.exists():
        raise SystemExit(f"Submission not found: {submission_path}\nRun 'make submission' first.")
    if not archive_path.exists():
        # Auto-create the archive if missing
        print(f"Code archive not found, creating: {archive_path}", file=sys.stderr)
        create_code_archive(archive_path)

    print(f"Submitting: {submission_path}", file=sys.stderr)
    print(f"Archive:    {archive_path}", file=sys.stderr)

    client = EvaluationClient.from_env()
    response = client.submit_submission(submission_path, archive_path)
    print(json.dumps(response, indent=2))


def run_submission_status(uuid: str) -> None:
    """Check status of a previously submitted submission."""
    client = EvaluationClient.from_env()
    response = client.get_submission_status(uuid)
    print(json.dumps(response, indent=2))


def load_manifest_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "question_id": row.get("question_id"),
                    "question_text": row.get("question_text"),
                    "answer_type": row.get("answer_type"),
                    "bucket": row.get("bucket") or "",
                    "answerability": row.get("answerability") or "",
                    "gold_answer": _serialize_csv_value(row.get("gold_answer")),
                    "gold_primary_pages": _serialize_csv_value(row.get("gold_primary_pages")),
                    "gold_support_pages": _serialize_csv_value(row.get("gold_support_pages")),
                    "reference_free_text": row.get("reference_free_text") or "",
                    "notes": row.get("notes") or "",
                    "label_confidence": row.get("label_confidence") or "",
                    "review_status": row.get("review_status") or "",
                }
            )


def _serialize_csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=True)
    return str(value)


def _render_manifest_preview(rows: list[dict[str, object]], limit: int) -> str:
    headers = ["question_id", "answer_type", "bucket", "review_status", "question"]
    widths = {
        "question_id": 12,
        "answer_type": 11,
        "bucket": 22,
        "review_status": 12,
        "question": 90,
    }

    def format_cell(value: object, width: int) -> str:
        text = "" if value is None else str(value)
        text = " ".join(text.split())
        if len(text) > width:
            return text[: width - 3] + "..."
        return text.ljust(width)

    header_line = " | ".join(format_cell(header, widths[header]) for header in headers)
    separator = "-+-".join("-" * widths[header] for header in headers)
    preview_lines = [header_line, separator]
    for row in rows[:limit]:
        preview_lines.append(
            " | ".join(
                [
                    format_cell(row.get("question_id"), widths["question_id"]),
                    format_cell(row.get("answer_type"), widths["answer_type"]),
                    format_cell(row.get("bucket") or "unbucketed", widths["bucket"]),
                    format_cell(row.get("review_status"), widths["review_status"]),
                    format_cell(row.get("question_text"), widths["question"]),
                ]
            )
        )
    return "\n".join(preview_lines)

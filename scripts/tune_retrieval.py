#!/usr/bin/env python3
"""Tune retrieval weights using cached plans+embeddings. No LLM calls.

Two-step: precompute raw search sources (SQL, once), then sweep weights/K/features
instantly (pure math, ~0.1s per config at 851 Qs).

Usage:
    python scripts/tune_retrieval.py                       # eval current config
    python scripts/tune_retrieval.py --detail              # show recall failures
    python scripts/tune_retrieval.py --breakdown           # per-route + per-type
    python scripts/tune_retrieval.py --ablate              # feature ablation
    python scripts/tune_retrieval.py --tune-weights        # RRF weight sweep
    python scripts/tune_retrieval.py --tune-k-matrix       # K matrix sweep (route × answer_type)
    python scripts/tune_retrieval.py --full                # weights + ablation + K matrix
    python scripts/tune_retrieval.py --rrf-scoped-vec 4.0  # test specific config
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import sqlite_vec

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
    _CASE_NUMBER_RE,
    _LEGAL_CITATION_RE,
    _diversify_case_docs,
    normalize_case_number,
    rrf_fuse,
    sanitize_fts_query,
)
from agentic_legal_rag.retrieval.builder import serialize_float32


# ---------------------------------------------------------------------------
# Tunable config
# ---------------------------------------------------------------------------

@dataclass
class RetrievalConfig:
    """All tunable retrieval parameters."""

    # RRF source weights (tuned on final dataset, 4th run)
    rrf_fts: float = 0.5
    rrf_section_vec: float = 0.5
    rrf_summary_vec: float = 0.0  # disabled
    rrf_page_vec: float = 0.5    # global page vectors
    rrf_article: float = 1.0
    rrf_scoped_vec: float = 1.0
    rrf_scoped_fts: float = 0.0  # disabled

    # BM25 column weights
    bm25_search_text: float = 1.0
    bm25_entity_names: float = 2.0
    bm25_aliases: float = 1.5
    bm25_retrieval_summary: float = 2.0
    bm25_article_references: float = 1.5

    # K matrix: (route, answer_type) -> K, mirrors pipeline._K_MATRIX
    k_matrix: dict[tuple[str, str], int] = field(default_factory=lambda: dict(PIPELINE_K_MATRIX))
    k_default: int = PIPELINE_K_DEFAULT
    k_pages_per_doc: int = PIPELINE_K_PAGES_PER_DOC

    # Boost weights per route
    boost_case: tuple[float, float] = (0.5, 0.3)
    boost_multi_doc: tuple[float, float] = (0.5, 0.6)
    boost_overlap: tuple[float, float] = (0.5, 0.6)
    boost_law: tuple[float, float] = (0.3, 0.1)
    boost_general: tuple[float, float] = (0.5, 0.4)

    # Search parameters
    search_top_k: int = 45
    corpus_scan_k: int = 60  # top-N cutoff for corpus scan questions
    diversity_min_per_doc: int = 2
    rrf_k: int = 60

    # Feature toggles
    enable_boost: bool = True
    enable_diversity: bool = True
    enable_p1_injection: bool = True
    enable_p2_injection: bool = True  # overlap/multi_doc only
    enable_last_page_injection: bool = True
    enable_rescue: bool = True  # law route only
    enable_expansion_case_lookup: bool = True
    enable_expansion_article_lookup: bool = True

    # Precision controls
    p2_answer_types: set[str] | None = None  # None = all types; set limits p2 to these
    scoped_only_routes: set[str] = field(default_factory=set)  # Zero global sources for these routes
    k_pages_per_doc_by_route: dict[str, int] = field(default_factory=dict)  # per-route n override


    def effective_k(self, route: str, target_doc_ids: set[str] | None = None,
                    answer_type: str = "free_text") -> int:
        """Return K from the (route, answer_type) matrix, with n*ppd override for scoped routes."""
        base_k = self.k_matrix.get((route, answer_type), self.k_default)
        n = len(target_doc_ids) if target_doc_ids else 0
        if n > 0:
            ppd = self.k_pages_per_doc_by_route.get(route, self.k_pages_per_doc)
            return max(base_k, n * ppd)
        return base_k

    def boost_weights(self, route: str) -> tuple[float, float]:
        return {
            ROUTE_CASE: self.boost_case, ROUTE_MULTI_DOC: self.boost_multi_doc,
            ROUTE_OVERLAP: self.boost_overlap, ROUTE_LAW: self.boost_law,
            ROUTE_GENERAL: self.boost_general,
        }.get(route, (0.5, 0.3))

    def bm25_weights_tuple(self) -> tuple[float, ...]:
        return (self.bm25_search_text, self.bm25_entity_names, self.bm25_aliases,
                self.bm25_retrieval_summary, self.bm25_article_references)


# ---------------------------------------------------------------------------
# RRF fusion with configurable weights
# ---------------------------------------------------------------------------

def fuse_sources(
    raw: dict[str, list[tuple[str, int, float]]],
    cfg: RetrievalConfig,
) -> list[SearchResult]:
    """RRF-fuse pre-collected source lists with configurable weights."""
    source_weight_pairs = [
        ("fts", cfg.rrf_fts), ("section_vec", cfg.rrf_section_vec),
        ("summary_vec", cfg.rrf_summary_vec), ("page_vec", cfg.rrf_page_vec),
        ("article", cfg.rrf_article),
        ("scoped_vec", cfg.rrf_scoped_vec), ("scoped_fts", cfg.rrf_scoped_fts),
    ]
    ranked_lists, weights, labels = [], [], []
    for name, weight in source_weight_pairs:
        if raw.get(name):
            ranked_lists.append(raw[name])
            weights.append(weight)
            labels.append(name)
    if not ranked_lists:
        return []
    return rrf_fuse(ranked_lists, k=cfg.rrf_k, weights=weights, source_labels=labels)


# ---------------------------------------------------------------------------
# TunableSearcher — DB access layer (runs SQL once during precompute)
# ---------------------------------------------------------------------------

class TunableSearcher:
    """Wraps a DB connection for raw source collection."""

    def __init__(self, db_path: Path):
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.enable_load_extension(True)
        sqlite_vec.load(self._db)
        self._db.enable_load_extension(False)
        self._lock = threading.Lock()
        self._case_index = self._build_case_index()
        self._has_summary_vectors = self._table_exists("summary_vectors")
        self._has_page_vectors = self._table_exists("page_vectors")
        self._has_page_embeddings = self._table_exists("page_embeddings")
        self._has_article_index = self._table_exists("article_index")

    def _q(self, sql, params=()):
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _table_exists(self, name):
        return bool(self._q(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (name,),
        ))

    def _build_case_index(self):
        index: dict[str, list[str]] = {}
        for doc_id, text in self._q("SELECT doc_id, plain_text FROM pages"):
            for m in _CASE_NUMBER_RE.finditer(text or ""):
                cn = normalize_case_number(m.group(0))
                index.setdefault(cn, [])
                if doc_id not in index[cn]:
                    index[cn].append(doc_id)
        return index

    def search_raw(
        self,
        query: str,
        query_embedding: list[float],
        cfg: RetrievalConfig,
        scope_doc_ids: set[str] | None = None,
    ) -> dict[str, list[tuple[str, int, float]]]:
        """Collect raw source lists (no fusion). Reusable across weight sweeps."""
        bw = cfg.bm25_weights_tuple()

        # 1. FTS
        cleaned = sanitize_fts_query(query)
        fts_list: list[tuple[str, int, float]] = []
        if cleaned:
            rows = self._q(
                f"""SELECT p.doc_id, p.page_number,
                    bm25(pages_fts, {bw[0]}, {bw[1]}, {bw[2]}, {bw[3]}, {bw[4]}) AS score
                FROM pages_fts
                JOIN pages p ON p.rowid = pages_fts.rowid
                WHERE pages_fts MATCH ?
                ORDER BY score LIMIT ?""",
                (cleaned, cfg.search_top_k),
            )
            fts_list = [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

        # 2. Section vectors
        query_bytes = serialize_float32(query_embedding)
        rows = self._q(
            """SELECT bv.section_rowid, s.doc_id, s.page_numbers_json, bv.distance
            FROM block_vectors bv JOIN sections s ON s.rowid = bv.section_rowid
            WHERE bv.embedding MATCH ? AND k = ? ORDER BY bv.distance""",
            (query_bytes, cfg.search_top_k),
        )
        section_vec_list: list[tuple[str, int, float]] = []
        seen_sp: set[tuple[str, int]] = set()
        for _rid, doc_id, pnj, dist in rows:
            for pn in json.loads(pnj) if pnj else []:
                key = (str(doc_id), pn)
                if key not in seen_sp:
                    seen_sp.add(key)
                    section_vec_list.append((str(doc_id), pn, float(dist)))

        # 3. Summary vectors
        summary_vec_list: list[tuple[str, int, float]] = []
        if self._has_summary_vectors:
            rows = self._q(
                """SELECT sv.page_rowid, p.doc_id, p.page_number, sv.distance
                FROM summary_vectors sv JOIN pages p ON p.rowid = sv.page_rowid
                WHERE sv.embedding MATCH ? AND k = ? ORDER BY sv.distance""",
                (query_bytes, cfg.search_top_k),
            )
            summary_vec_list = [(str(r[1]), int(r[2]), float(r[3])) for r in rows]

        # 3b. Page vectors (global page-level embeddings)
        page_vec_list: list[tuple[str, int, float]] = []
        if self._has_page_vectors:
            rows = self._q(
                """SELECT pv.page_rowid, p.doc_id, p.page_number, pv.distance
                FROM page_vectors pv JOIN pages p ON p.rowid = pv.page_rowid
                WHERE pv.embedding MATCH ? AND k = ? ORDER BY pv.distance""",
                (query_bytes, cfg.search_top_k),
            )
            page_vec_list = [(str(r[1]), int(r[2]), float(r[3])) for r in rows]

        # 4. Article lookup
        article_list: list[tuple[str, int, float]] = []
        if self._has_article_index:
            citations = _LEGAL_CITATION_RE.findall(query)
            if citations:
                from agentic_legal_rag.retrieval.indexes import normalize_article_ref
                normalized = list(dict.fromkeys(normalize_article_ref(c) for c in citations))
                ph = ",".join(["?"] * len(normalized))
                if scope_doc_ids:
                    dph = ",".join(["?"] * len(scope_doc_ids))
                    rows = self._q(
                        f"SELECT doc_id, page_number FROM article_index WHERE article_ref IN ({ph}) AND doc_id IN ({dph})",
                        tuple(normalized + list(scope_doc_ids)),
                    )
                else:
                    rows = self._q(
                        f"SELECT doc_id, page_number FROM article_index WHERE article_ref IN ({ph})",
                        tuple(normalized),
                    )
                seen_a: set[tuple[str, int]] = set()
                for r in rows:
                    key = (str(r[0]), int(r[1]))
                    if key not in seen_a:
                        seen_a.add(key)
                        article_list.append((key[0], key[1], 1.0))

        # 5+6. Scoped search
        case_doc_ids = scope_doc_ids
        if case_doc_ids is None:
            matches = _CASE_NUMBER_RE.findall(query)
            if matches:
                case_doc_ids = set()
                for m in matches:
                    cn = normalize_case_number(m)
                    for did in self._case_index.get(cn, []):
                        case_doc_ids.add(did)
                if not case_doc_ids:
                    case_doc_ids = None

        scoped_vec_list: list[tuple[str, int, float]] = []
        scoped_fts_list: list[tuple[str, int, float]] = []
        if case_doc_ids and self._has_page_embeddings:
            ph = ",".join(["?"] * len(case_doc_ids))
            rows = self._q(
                f"""SELECT doc_id, page_number, vec_distance_cosine(embedding, ?) AS distance
                FROM page_embeddings WHERE doc_id IN ({ph})
                ORDER BY distance ASC LIMIT ?""",
                (query_bytes, *case_doc_ids, cfg.search_top_k),
            )
            scoped_vec_list = [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

            stripped = _CASE_NUMBER_RE.sub("", query)
            scoped_cleaned = sanitize_fts_query(stripped)
            if scoped_cleaned:
                rows = self._q(
                    f"""SELECT p.doc_id, p.page_number,
                        bm25(pages_fts, {bw[0]}, {bw[1]}, {bw[2]}, {bw[3]}, {bw[4]}) AS score
                    FROM pages_fts JOIN pages p ON p.rowid = pages_fts.rowid
                    WHERE pages_fts MATCH ? AND p.doc_id IN ({ph})
                    ORDER BY score LIMIT ?""",
                    (scoped_cleaned, *case_doc_ids, cfg.search_top_k),
                )
                scoped_fts_list = [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

        return {
            "fts": fts_list, "section_vec": section_vec_list,
            "summary_vec": summary_vec_list, "page_vec": page_vec_list,
            "article": article_list,
            "scoped_vec": scoped_vec_list, "scoped_fts": scoped_fts_list,
        }

    def scoped_fts_search(
        self, query: str, doc_ids: set[str], limit: int = 50,
    ) -> list[tuple[str, int, float]]:
        """Scoped FTS for rescue_target_doc_pages."""
        if not doc_ids:
            return []
        stripped = _CASE_NUMBER_RE.sub("", query)
        cleaned = sanitize_fts_query(stripped)
        if not cleaned:
            return []
        bw = RetrievalConfig().bm25_weights_tuple()
        ph = ",".join(["?"] * len(doc_ids))
        rows = self._q(
            f"""SELECT p.doc_id, p.page_number,
                bm25(pages_fts, {bw[0]}, {bw[1]}, {bw[2]}, {bw[3]}, {bw[4]}) AS score
            FROM pages_fts JOIN pages p ON p.rowid = pages_fts.rowid
            WHERE pages_fts MATCH ? AND p.doc_id IN ({ph})
            ORDER BY score LIMIT ?""",
            (cleaned, *doc_ids, limit),
        )
        return [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

    def scoped_vector_search(
        self, query_embedding: list[float], doc_ids: set[str], limit: int = 50,
    ) -> list[tuple[str, int, float]]:
        """Scoped vector search for rescue_target_doc_pages."""
        if not doc_ids or not self._has_page_embeddings or not query_embedding:
            return []
        query_bytes = serialize_float32(query_embedding)
        ph = ",".join(["?"] * len(doc_ids))
        rows = self._q(
            f"""SELECT doc_id, page_number, vec_distance_cosine(embedding, ?) AS distance
            FROM page_embeddings WHERE doc_id IN ({ph})
            ORDER BY distance ASC LIMIT ?""",
            (query_bytes, *doc_ids, limit),
        )
        return [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

    def search_fts_and_lookups(
        self, query: str, cfg: RetrievalConfig, top_k: int = 50,
    ) -> list[SearchResult]:
        """FTS + case_lookup + article_lookup for expansion sub-queries."""
        bw = cfg.bm25_weights_tuple()
        cleaned = sanitize_fts_query(query)
        fts_list: list[tuple[str, int, float]] = []
        if cleaned:
            rows = self._q(
                f"""SELECT p.doc_id, p.page_number,
                    bm25(pages_fts, {bw[0]}, {bw[1]}, {bw[2]}, {bw[3]}, {bw[4]}) AS score
                FROM pages_fts JOIN pages p ON p.rowid = pages_fts.rowid
                WHERE pages_fts MATCH ? ORDER BY score LIMIT ?""",
                (cleaned, top_k),
            )
            fts_list = [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

        case_list: list[tuple[str, int, float]] = []
        case_matches = _CASE_NUMBER_RE.findall(query) if cfg.enable_expansion_case_lookup else []
        if case_matches:
            doc_ids: list[str] = []
            seen_docs: set[str] = set()
            for m in case_matches:
                cn = normalize_case_number(m)
                for doc_id in self._case_index.get(cn, []):
                    if doc_id not in seen_docs:
                        seen_docs.add(doc_id)
                        doc_ids.append(doc_id)
            if doc_ids:
                ph = ",".join(["?"] * len(doc_ids))
                rows = self._q(
                    f"SELECT doc_id, page_number FROM pages WHERE doc_id IN ({ph}) ORDER BY doc_id, page_number",
                    tuple(doc_ids),
                )
                case_list = [(str(r[0]), int(r[1]), 1.0) for r in rows]

        article_list: list[tuple[str, int, float]] = []
        if self._has_article_index and cfg.enable_expansion_article_lookup:
            citations = _LEGAL_CITATION_RE.findall(query)
            if citations:
                from agentic_legal_rag.retrieval.indexes import normalize_article_ref
                normalized = list(dict.fromkeys(normalize_article_ref(c) for c in citations))
                ph = ",".join(["?"] * len(normalized))
                rows = self._q(
                    f"SELECT doc_id, page_number FROM article_index WHERE article_ref IN ({ph})",
                    tuple(normalized),
                )
                seen_a: set[tuple[str, int]] = set()
                for r in rows:
                    key = (str(r[0]), int(r[1]))
                    if key not in seen_a:
                        seen_a.add(key)
                        article_list.append((key[0], key[1], 1.0))

        ranked_lists: list[list[tuple[str, int, float]]] = [fts_list]
        weights = [1.0]
        if case_list:
            ranked_lists.append(case_list)
            weights.append(3.0)  # matches HybridSearcher.search_fts_and_lookups
        if article_list:
            ranked_lists.append(article_list)
            weights.append(1.0)  # matches HybridSearcher.search_fts_and_lookups
        return rrf_fuse(ranked_lists, weights=weights)[:top_k]

    def close(self):
        self._db.close()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

_TUNE_BETA = 2.5  # overridable via --beta CLI flag


def score_one(
    gold_pages: list[dict],
    retrieved_pages: list[tuple[str, int]],
) -> dict:
    """Score retrieval for one question."""
    gold_set = {(p["doc_id"], p["page_number"]) for p in gold_pages}
    ret_set = set(retrieved_pages)

    if not gold_set:
        return {"recall": 1.0, "precision": 1.0, "f_beta": 1.0,
                "gold_count": 0, "retrieved_count": len(ret_set)}

    tp = len(gold_set & ret_set)
    recall = tp / len(gold_set)
    precision = tp / len(ret_set) if ret_set else 0.0

    beta = _TUNE_BETA
    beta2 = beta * beta
    f_beta = ((1 + beta2) * precision * recall / (beta2 * precision + recall)
              if precision + recall > 0 else 0.0)

    return {
        "recall": recall, "precision": precision, "f_beta": f_beta,
        "gold_count": len(gold_set), "retrieved_count": len(ret_set),
        "missing": [(d, p) for d, p in gold_set - ret_set],
    }


# ---------------------------------------------------------------------------
# Precompute + Evaluate (the core two-step)
# ---------------------------------------------------------------------------

def precompute_sources(
    cached_questions: list[dict],
    searcher: TunableSearcher,
    cfg: RetrievalConfig,
) -> list[dict]:
    """Run SQL queries once per question, return raw source lists + expansion data."""
    precomputed = []
    for entry in cached_questions:
        gold_pages = entry["gold_pages"]
        if not gold_pages:
            continue

        plan = entry["plan"]
        scope_doc_ids = set(plan["target_doc_ids"]) if plan["target_doc_ids"] else None

        raw = searcher.search_raw(
            entry["question_text"], entry["embedding"], cfg, scope_doc_ids=scope_doc_ids,
        )

        expansion_best: dict[tuple[str, int], float] = {}
        decomposition = plan.get("decomposition", [])
        expansion = plan.get("expansion", [])
        if decomposition or expansion:
            for sub_q in decomposition + expansion:
                for r in searcher.search_fts_and_lookups(sub_q, cfg, top_k=45):
                    key = (r.doc_id, r.page_number)
                    if key not in expansion_best or r.rrf_score > expansion_best[key]:
                        expansion_best[key] = r.rrf_score

        precomputed.append({
            "raw": raw, "expansion_best": expansion_best, "plan": plan,
            "gold_pages": gold_pages, "question_id": entry["question_id"],
            "question_text": entry["question_text"],
            "answer_type": entry["answer_type"], "bucket": entry["bucket"],
            "embedding": entry["embedding"],
        })
    return precomputed


# Module-level caches set during main() for evaluate() to use
_rescue_searcher = None  # HybridSearcher for rescue (needs scoped_fts/vec)
_last_page_cache: dict[str, int] | None = None  # {doc_id: max_page_number}


def _evaluate_questions(
    precomputed: list[dict],
    cfg: RetrievalConfig,
) -> list[dict]:
    """Score each question, return per-question result list (no aggregation)."""
    results = []

    for pc in precomputed:
        plan = pc["plan"]
        route = plan["route"]
        scope_doc_ids = set(plan["target_doc_ids"]) if plan["target_doc_ids"] else None
        is_corpus_scan = bool(_CORPUS_SCAN_RE.match(pc["question_text"]))

        # Step 1: Fuse with current weights
        # Scoped-only: zero global sources for specified routes with resolved docs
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
        case_doc_ids = set(plan["target_doc_ids"]) if plan["target_doc_ids"] else set()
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

        # Step 5: Page injection (p1, p2, last page)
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

        # Score
        result = score_one(pc["gold_pages"], page_refs)
        result["question_id"] = pc["question_id"][:8]
        result["route"] = route
        result["answer_type"] = pc["answer_type"]
        result["bucket"] = pc["bucket"]

        # Failure investigation: check which raw sources contain each missing page
        if result["recall"] < 1.0 - 1e-9:
            missing_analysis = []
            for d, p in result.get("missing", []):
                src_hits = []
                for src_name, src_list in pc["raw"].items():
                    for rank, (sd, sp, _sc) in enumerate(src_list):
                        if sd == d and sp == p:
                            src_hits.append(f"{src_name}(r{rank})")
                            break
                in_plan = d in (set(plan["target_doc_ids"]) if plan["target_doc_ids"] else set())
                missing_analysis.append({
                    "page": f"{d[:8]}:p{p}",
                    "sources": src_hits,
                    "in_plan": in_plan,
                })
            result["missing_analysis"] = missing_analysis

        results.append(result)

    return results


def evaluate(
    precomputed: list[dict],
    cfg: RetrievalConfig,
    detail: bool = False,
) -> dict:
    """Score a config using precomputed sources. No SQL. ~0.1s for 851 Qs."""
    return _aggregate(_evaluate_questions(precomputed, cfg), detail)


def evaluate_per_route(
    precomputed: list[dict],
    route_configs: dict[str, RetrievalConfig],
    default_cfg: RetrievalConfig,
    detail: bool = False,
) -> dict:
    """Evaluate with per-route configs, fall back to default for unspecified routes."""
    all_results = []
    by_route: dict[str, list[dict]] = {}
    for pc in precomputed:
        by_route.setdefault(pc["plan"]["route"], []).append(pc)
    for route, pcs in by_route.items():
        cfg = route_configs.get(route, default_cfg)
        all_results.extend(_evaluate_questions(pcs, cfg))
    return _aggregate(all_results, detail)


def _aggregate(results: list[dict], detail: bool = False) -> dict:
    """Aggregate per-question scores with per-route and per-type breakdowns."""
    scored = [r for r in results if r["gold_count"] > 0]
    if not scored:
        return {"f_beta": 0, "recall": 0, "precision": 0, "perfect": 0, "total": 0}

    imperfect = [r for r in scored if r["recall"] < 1.0 - 1e-9]

    avg_pages = sum(r["retrieved_count"] for r in scored) / len(scored)
    summary = {
        "f_beta": round(sum(r["f_beta"] for r in scored) / len(scored), 4),
        "recall": round(sum(r["recall"] for r in scored) / len(scored), 4),
        "precision": round(sum(r["precision"] for r in scored) / len(scored), 4),
        "perfect": sum(1 for r in scored if r["recall"] >= 1.0 - 1e-9),
        "total": len(scored),
        "avg_pages": round(avg_pages, 1),
    }

    # Breakdowns by route and answer_type
    for key in ("route", "answer_type"):
        groups: dict[str, list[dict]] = {}
        for r in scored:
            groups.setdefault(r[key], []).append(r)
        summary[f"by_{key}"] = {
            g: {
                "perfect": sum(1 for r in rs if r["recall"] >= 1.0 - 1e-9),
                "total": len(rs),
                "recall": round(sum(r["recall"] for r in rs) / len(rs), 4),
                "f_beta": round(sum(r["f_beta"] for r in rs) / len(rs), 4),
                "precision": round(sum(r["precision"] for r in rs) / len(rs), 4),
                "avg_pages": round(sum(r["retrieved_count"] for r in rs) / len(rs), 1),
            }
            for g, rs in sorted(groups.items())
        }

    # Cross-tabulation: route × answer_type
    cells: dict[tuple[str, str], list[dict]] = {}
    for r in scored:
        cells.setdefault((r["route"], r["answer_type"]), []).append(r)
    summary["by_cell"] = {}
    for (rt, at), rs in sorted(cells.items()):
        summary["by_cell"][f"{rt}/{at}"] = {
            "perfect": sum(1 for r in rs if r["recall"] >= 1.0 - 1e-9),
            "total": len(rs),
            "recall": round(sum(r["recall"] for r in rs) / len(rs), 4),
            "f_beta": round(sum(r["f_beta"] for r in rs) / len(rs), 4),
            "precision": round(sum(r["precision"] for r in rs) / len(rs), 4),
            "avg_pages": round(sum(r["retrieved_count"] for r in rs) / len(rs), 1),
        }

    if detail and imperfect:
        _SRC_SHORT = {
            "scoped_vec": "sv", "scoped_fts": "sf", "section_vec": "sec",
            "page_vec": "pv", "summary_vec": "sum", "fts": "fts", "article": "art",
        }
        print(f"\n  Recall failures ({len(imperfect)}):")
        print(f"    {'QID':<10s} {'Route/Type':<22s} {'Recall':>6s} {'Gold':>4s} {'Ret':>4s}  Missing")
        print(f"    {'':->10s} {'':->22s} {'':->6s} {'':->4s} {'':->4s}  {'':->40s}")
        for r in sorted(imperfect, key=lambda x: x["recall"]):
            # Build compact missing-page descriptions with inline source hints
            parts = []
            for ma in r.get("missing_analysis", []):
                pg = ma["page"]
                if not ma["sources"]:
                    hint = "--"
                else:
                    # Shorten: "scoped_vec(r7)" -> "sv:7"
                    bits = []
                    for s in ma["sources"]:
                        for long, short in _SRC_SHORT.items():
                            if s.startswith(long):
                                rank = s.split("(r")[1].rstrip(")") if "(r" in s else ""
                                bits.append(f"{short}:{rank}" if rank else short)
                                break
                        else:
                            bits.append(s)
                    hint = " ".join(bits)
                plan_tag = "" if ma["in_plan"] else " NP"
                parts.append(f"{pg}({hint}{plan_tag})")
            # Fallback if no analysis
            if not parts:
                parts = [f"{d[:8]}:p{p}" for d, p in r.get("missing", [])]
            missing_str = "  ".join(parts)
            rt_type = f"{r['route']}/{r['answer_type']}"
            print(f"    {r['question_id']:<10s} {rt_type:<22s} {r['recall']:>6.3f} {r['gold_count']:>4d}"
                  f" {r['retrieved_count']:>4d}  {missing_str}")

    return summary


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def print_summary(r: dict, label: str = ""):
    """Print one eval result with breakdowns."""
    prefix = f"{label}: " if label else ""
    pages_str = f"  AvgPages={r['avg_pages']:.1f}" if "avg_pages" in r else ""
    print(f"\n{prefix}F-beta={r['f_beta']:.4f}  Recall={r['recall']:.4f}"
          f"  Precision={r['precision']:.4f}  Perfect={r['perfect']}/{r['total']}{pages_str}")


def print_breakdowns(r: dict):
    """Print per-route and per-type breakdowns."""
    for key in ("by_route", "by_answer_type"):
        if key not in r:
            continue
        print(f"\n  {key.replace('by_', '').replace('_', ' ').title()} breakdown:")
        print(f"    {'Group':<14s} {'Perfect':>10s} {'Recall':>7s} {'F-beta':>7s} {'Prec':>7s} {'Pages':>6s}")
        print("    " + "-" * 60)
        for group, stats in r[key].items():
            print(f"    {group:<14s} {stats['perfect']:>4d}/{stats['total']:<4d}"
                  f"    {stats['recall']:>7.4f} {stats['f_beta']:>7.4f}"
                  f" {stats.get('precision',0):>7.4f} {stats.get('avg_pages',0):>6.1f}")


def print_cell_table(r: dict):
    """Print route × answer_type cross-tabulation grids."""
    if "by_cell" not in r:
        return
    routes = ["case", "law", "multi_doc", "overlap", "general"]
    answer_types = ["boolean", "date", "number", "name", "names", "free_text"]

    for metric in ("avg_pages", "f_beta", "precision"):
        label = {"avg_pages": "Avg Pages", "f_beta": "F-beta", "precision": "Precision"}[metric]
        fmt = "{:>10.1f}" if metric == "avg_pages" else "{:>10.4f}"
        print(f"\n  Per-cell {label} (route × answer_type):")
        print(f"  {'':>12s}", end="")
        for at in answer_types:
            print(f" {at:>10s}", end="")
        print()
        for route in routes:
            print(f"  {route:>12s}", end="")
            for at in answer_types:
                cell = r["by_cell"].get(f"{route}/{at}")
                if cell:
                    print(f" {fmt.format(cell[metric])}", end="")
                else:
                    print(f" {'---':>10s}", end="")
            print()


def _print_table(rows: list[tuple[str, dict]], baseline_recall: float):
    """Print a sorted table of (name, eval_result) tuples."""
    print(f"  {'Config':<22s} {'Recall':>7s} {'Delta':>7s} {'Perfect':>10s} {'F-beta':>7s} {'Prec':>7s}")
    print("  " + "-" * 65)
    for name, r in rows:
        delta = r["recall"] - baseline_recall
        marker = " ***" if delta < -0.005 else (" ++" if delta > 0.005 else "")
        print(f"  {name:<22s} {r['recall']:>7.4f} {delta:>+7.4f}"
              f" {r['perfect']:>4d}/{r['total']:<4d}  {r['f_beta']:>7.4f} {r['precision']:>7.4f}{marker}")


# ---------------------------------------------------------------------------
# Ablation configs (defined once)
# ---------------------------------------------------------------------------

ABLATION_CONFIGS = {
    # Boolean feature toggles only. Weight-based ablation (setting weight=0)
    # is covered by weight sweep which includes 0.0 in ranges.
    # Expansion lookups + BM25 column weights are baked into precomputed data
    # and can't be ablated without re-precomputing.
    "no_boost":         {"enable_boost": False},
    "no_diversity":     {"enable_diversity": False},
    "no_p1_inject":     {"enable_p1_injection": False},
    "no_p2_inject":     {"enable_p2_injection": False},
    "no_last_page":     {"enable_last_page_injection": False},
    "no_rescue":        {"enable_rescue": False},
}


def planner_report(cached_questions: list[dict]):
    """Report planner classification accuracy on adversarial questions."""
    total = len(cached_questions)
    answerable_counts: dict[str, int] = {}
    needs_last = 0
    adversarial_correct = 0
    adversarial_total = 0
    adversarial_wrong: list[str] = []

    for entry in cached_questions:
        plan = entry["plan"]
        ans = plan.get("answerable", "normal_corpus_question")
        answerable_counts[ans] = answerable_counts.get(ans, 0) + 1
        if plan.get("needs_last_pages"):
            needs_last += 1

        # Gold pages empty = unanswerable question
        is_unanswerable = not entry["gold_pages"]
        if is_unanswerable:
            adversarial_total += 1
            if ans == "general_knowledge_or_off_topic":
                adversarial_correct += 1
            else:
                adversarial_wrong.append(f"{entry['question_id'][:8]} classified={ans}")
        else:
            # Answerable question marked as off-topic = false positive
            if ans == "general_knowledge_or_off_topic":
                adversarial_wrong.append(
                    f"{entry['question_id'][:8]} FALSE POSITIVE: answerable marked off-topic"
                )

    print(f"\n{'='*75}")
    print("PLANNER REPORT")
    print(f"{'='*75}")
    print(f"\n  Answerable classification ({total} questions):")
    for cls, count in sorted(answerable_counts.items()):
        print(f"    {cls}: {count} ({count*100/total:.1f}%)")
    print(f"\n  needs_last_pages: {needs_last} ({needs_last*100/total:.1f}%)")
    print(f"\n  Adversarial accuracy: {adversarial_correct}/{adversarial_total}"
          f" ({adversarial_correct*100/adversarial_total:.1f}% correct)" if adversarial_total else "")
    if adversarial_wrong:
        print(f"\n  Issues ({len(adversarial_wrong)}):")
        for w in adversarial_wrong[:20]:
            print(f"    {w}")


# ---------------------------------------------------------------------------
# Tuning modes
# ---------------------------------------------------------------------------

def ablate(precomputed: list[dict], base_cfg: RetrievalConfig | None = None):
    """Feature ablation: toggle each feature off at fixed K for honest comparison."""
    if base_cfg is None:
        base_cfg = RetrievalConfig()
    # Fixed K=20 everywhere so features are compared honestly (not K-dependent)
    fixed = replace(base_cfg, k_matrix={}, k_default=20)
    baseline = evaluate(precomputed, fixed)
    rows = [("baseline", baseline)]
    for name, overrides in ABLATION_CONFIGS.items():
        rows.append((name, evaluate(precomputed, replace(fixed, **overrides))))

    rows.sort(key=lambda x: (x[1]["recall"], x[1]["f_beta"]), reverse=True)
    print(f"\n{'='*75}")
    print("FEATURE ABLATION at fixed K=20 (sorted by recall)")
    print(f"{'='*75}")
    _print_table(rows, baseline["recall"])


def tune_weights(precomputed: list[dict]) -> RetrievalConfig:
    """Sweep RRF weights (including 0.0), return best config.

    Grid: fts × section_vec × summary_vec × page_vec × scoped_vec
    = 4 × 4 × 3 × 3 × 4 = 576 combos (~60s).
    """
    candidates = []
    for fts_w in [0.0, 0.5, 1.0, 1.5]:
        for sec_w in [0.0, 0.5, 1.0, 2.0]:
            for sum_w in [0.0, 0.5, 1.0]:
                for pv_w in [0.0, 0.5, 1.0]:
                    for sc_w in [1.0, 2.0, 3.0, 4.0]:
                        cfg = RetrievalConfig(
                            rrf_fts=fts_w, rrf_section_vec=sec_w,
                            rrf_summary_vec=sum_w, rrf_page_vec=pv_w,
                            rrf_scoped_vec=sc_w,
                        )
                        r = evaluate(precomputed, cfg)
                        candidates.append((
                            f"f={fts_w} s={sec_w} su={sum_w} pv={pv_w} sc={sc_w}",
                            r, cfg,
                        ))

    # Find recall ceiling, then select best F-beta within 2 perfect questions of ceiling
    max_recall = max(r["recall"] for _, r, _ in candidates)
    max_perfect = max(r["perfect"] for _, r, _ in candidates)
    recall_floor = max_perfect - 2  # allow up to 2 fewer perfect questions

    # Sort: configs at/near recall ceiling first (by F-beta), then rest
    near_ceiling = [(d, r, c) for d, r, c in candidates if r["perfect"] >= recall_floor]
    near_ceiling.sort(key=lambda x: x[1]["f_beta"], reverse=True)
    below = [(d, r, c) for d, r, c in candidates if r["perfect"] < recall_floor]
    below.sort(key=lambda x: (x[1]["recall"], x[1]["f_beta"]), reverse=True)

    print(f"\n{'='*75}")
    print(f"WEIGHT TUNING ({len(candidates)} combos)")
    print(f"  Recall ceiling: {max_perfect} perfect ({max_recall:.4f})")
    print(f"  Near-ceiling (>={recall_floor} perfect): {len(near_ceiling)} configs, sorted by F-beta")
    print(f"{'='*75}")
    print(f"  Top 20 (near ceiling, best F-beta):")
    print(f"  {'Weights':<44s} {'Recall':>7s} {'Perfect':>10s} {'F-beta':>7s} {'Prec':>7s} {'Pages':>6s}")
    print("  " + "-" * 82)
    for desc, r, _ in near_ceiling[:20]:
        print(f"  {desc:<44s} {r['recall']:>7.4f} {r['perfect']:>4d}/{r['total']:<4d}"
              f"  {r['f_beta']:>7.4f} {r['precision']:>7.4f} {r.get('avg_pages',0):>6.1f}")

    best_desc, best_r, best_cfg = near_ceiling[0]
    print(f"\n  BEST (F-beta within recall floor): {best_desc}")
    print(f"    Recall={best_r['recall']:.4f}  F-beta={best_r['f_beta']:.4f}"
          f"  Precision={best_r['precision']:.4f}  Perfect={best_r['perfect']}/{best_r['total']}"
          f"  AvgPages={best_r.get('avg_pages',0):.1f}")

    # Also show max-recall config for comparison
    max_recall_cfg = max(candidates, key=lambda x: (x[1]["recall"], x[1]["f_beta"]))
    if max_recall_cfg[0] != best_desc:
        print(f"\n  MAX RECALL: {max_recall_cfg[0]}")
        print(f"    Recall={max_recall_cfg[1]['recall']:.4f}  F-beta={max_recall_cfg[1]['f_beta']:.4f}"
              f"  Precision={max_recall_cfg[1]['precision']:.4f}  Perfect={max_recall_cfg[1]['perfect']}/{max_recall_cfg[1]['total']}"
              f"  AvgPages={max_recall_cfg[1].get('avg_pages',0):.1f}")

    # Show failures with best config
    print(f"\n  Recall failures with best config:")
    evaluate(precomputed, best_cfg, detail=True)

    return best_cfg


def tune_k_matrix(precomputed: list[dict], base_cfg: RetrievalConfig | None = None, k_min: int = 6):
    """Sweep K per (route, answer_type) cell — best F-beta within 1 perfect of recall ceiling."""
    if base_cfg is None:
        base_cfg = RetrievalConfig()

    routes = [ROUTE_CASE, ROUTE_LAW, ROUTE_MULTI_DOC, ROUTE_OVERLAP, ROUTE_GENERAL]
    answer_types = ["boolean", "date", "number", "name", "names", "free_text"]

    # Group precomputed by (route, answer_type)
    groups: dict[tuple[str, str], list[dict]] = {}
    for pc in precomputed:
        key = (pc["plan"]["route"], pc["answer_type"])
        groups.setdefault(key, []).append(pc)

    print(f"\n{'='*75}")
    print("K MATRIX SWEEP (best F-beta per route × answer_type within recall floor)")
    print(f"{'='*75}")
    print(f"\n  {'Route':<12s} {'Type':<12s} {'N':>4s} {'BestK':>5s} {'Recall':>7s}"
          f" {'F-beta':>7s} {'Perfect':>10s} {'Pages':>6s}")
    print("  " + "-" * 75)

    k_matrix: dict[tuple[str, str], int] = {}

    for route in routes:
        for at in answer_types:
            pcs = groups.get((route, at), [])
            if not pcs:
                continue

            # Sweep K from k_min to 30, find best F-beta within 1 perfect of ceiling
            all_results = []
            for k in range(k_min, 31, 2):
                test_matrix = dict(base_cfg.k_matrix)
                test_matrix[(route, at)] = k
                cfg = replace(base_cfg, k_matrix=test_matrix)
                r = evaluate(pcs, cfg)
                all_results.append((k, r))

            max_perfect = max(r["perfect"] for _, r in all_results)
            recall_floor = max_perfect - 1  # allow at most 1 fewer perfect question
            near_ceil = [(k, r) for k, r in all_results if r["perfect"] >= recall_floor]

            # Best F-beta within recall floor
            best_k, best_r = max(near_ceil, key=lambda x: x[1]["f_beta"])

            k_matrix[(route, at)] = best_k
            print(f"  {route:<12s} {at:<12s} {len(pcs):>4d} {best_k:>5d}"
                  f" {best_r['recall']:>7.4f} {best_r['f_beta']:>7.4f}"
                  f" {best_r['perfect']:>4d}/{best_r['total']}"
                  f" {best_r.get('avg_pages',0):>6.1f}")

    # Print grid
    print(f"\n  K Matrix grid:")
    print(f"  {'':>12s}", end="")
    for at in answer_types:
        print(f" {at:>10s}", end="")
    print()
    for route in routes:
        print(f"  {route:>12s}", end="")
        for at in answer_types:
            k = k_matrix.get((route, at))
            print(f" {k:>10}" if k is not None else f" {'---':>10s}", end="")
        print()

    # Validate: full eval using the discovered matrix directly (no lossy compression)
    val_cfg = replace(base_cfg, k_matrix=k_matrix)
    val_r = evaluate(precomputed, val_cfg)
    print(f"\n  Validation (full matrix on all {val_r['total']} Qs):")
    print(f"    Recall={val_r['recall']:.4f}  F-beta={val_r['f_beta']:.4f}"
          f"  Precision={val_r['precision']:.4f}  Perfect={val_r['perfect']}/{val_r['total']}"
          f"  AvgPages={val_r.get('avg_pages',0):.1f}")

    # Print paste-ready dict for pipeline.py
    route_const = {
        ROUTE_CASE: "ROUTE_CASE", ROUTE_LAW: "ROUTE_LAW",
        ROUTE_MULTI_DOC: "ROUTE_MULTI_DOC", ROUTE_OVERLAP: "ROUTE_OVERLAP",
        ROUTE_GENERAL: "ROUTE_GENERAL",
    }
    print(f"\n  Paste-ready _K_MATRIX for pipeline.py:")
    for route in routes:
        parts = []
        for at in answer_types:
            k = k_matrix.get((route, at))
            if k is not None:
                parts.append(f"({route_const[route]}, \"{at}\"): {k}")
        if parts:
            print(f"    {',   '.join(parts)},")

    # Show failures with best matrix
    print(f"\n  Recall failures with best matrix:")
    evaluate(precomputed, val_cfg, detail=True)


def precision_analysis(precomputed: list[dict], base_cfg: RetrievalConfig | None = None):
    """Deep precision optimization: per-route weights, n sweep, K sweep at k_min=3."""
    if base_cfg is None:
        base_cfg = RetrievalConfig()

    routes = [ROUTE_CASE, ROUTE_LAW, ROUTE_MULTI_DOC, ROUTE_OVERLAP, ROUTE_GENERAL]

    # Split by route
    by_route: dict[str, list[dict]] = {}
    for pc in precomputed:
        by_route.setdefault(pc["plan"]["route"], []).append(pc)

    print(f"\n{'='*75}")
    print("PRECISION ANALYSIS")
    print(f"{'='*75}")

    # Baseline
    baseline = evaluate(precomputed, base_cfg)
    print_summary(baseline, "Baseline")
    print_cell_table(baseline)

    # ==================================================================
    # Part 1: Global n sweep (n=0,1,2,3)
    # ==================================================================
    print(f"\n{'='*75}")
    print("PART 1: GLOBAL n SWEEP (n*pages_per_doc override)")
    print(f"{'='*75}")
    _print_comparison_header()
    _print_comparison_row("baseline (n=3)", baseline, baseline)
    for n_val in [0, 1, 2]:
        cfg = replace(base_cfg, k_pages_per_doc=n_val)
        r = evaluate(precomputed, cfg)
        _print_comparison_row(f"n={n_val}", r, baseline)

    # ==================================================================
    # Part 2: Per-route n sweep
    # ==================================================================
    print(f"\n{'='*75}")
    print("PART 2: PER-ROUTE n SWEEP (best n per route)")
    print(f"{'='*75}")
    best_n_per_route: dict[str, int] = {}
    for route in routes:
        pcs = by_route.get(route, [])
        if not pcs:
            continue
        route_baseline = evaluate(pcs, base_cfg)
        print(f"\n  {route} ({len(pcs)} Qs)  baseline: F-beta={route_baseline['f_beta']:.4f}"
              f"  Prec={route_baseline['precision']:.4f}  Perfect={route_baseline['perfect']}/{route_baseline['total']}"
              f"  Pages={route_baseline.get('avg_pages',0):.1f}")
        best_fb, best_n = route_baseline["f_beta"], 3
        for n_val in [0, 1, 2]:
            cfg = replace(base_cfg, k_pages_per_doc_by_route={route: n_val})
            r = evaluate(pcs, cfg)
            loss = route_baseline["perfect"] - r["perfect"]
            marker = " ***" if loss > 1 else (" !" if loss == 1 else "")
            tag = ""
            if r["f_beta"] > best_fb and loss <= 1:
                best_fb, best_n = r["f_beta"], n_val
                tag = " <-- best"
            print(f"    n={n_val}: F-beta={r['f_beta']:.4f}  Prec={r['precision']:.4f}"
                  f"  Perfect={r['perfect']}/{r['total']}  Pages={r.get('avg_pages',0):.1f}{marker}{tag}")
        best_n_per_route[route] = best_n

    print(f"\n  Best n per route: {best_n_per_route}")
    # Evaluate combined per-route n
    n_cfg = replace(base_cfg, k_pages_per_doc_by_route=best_n_per_route)
    n_combined = evaluate(precomputed, n_cfg)
    print(f"  Combined per-route n:")
    _print_comparison_header()
    _print_comparison_row("baseline", baseline, baseline)
    _print_comparison_row("per-route n", n_combined, baseline)

    # ==================================================================
    # Part 3: Per-route RRF weight sweep
    # ==================================================================
    print(f"\n{'='*75}")
    print("PART 3: PER-ROUTE RRF WEIGHT SWEEP (top-5 per route)")
    print(f"{'='*75}")
    best_weights_per_route: dict[str, RetrievalConfig] = {}
    for route in routes:
        pcs = by_route.get(route, [])
        if not pcs:
            continue
        candidates = []
        # Focused grid: 3×3×3×3×2 = 162 combos per route
        for fts_w in [0.0, 0.5, 1.0]:
            for sec_w in [0.0, 0.5, 1.0]:
                for pv_w in [0.0, 0.5, 1.0]:
                    for sc_w in [0.0, 1.0, 2.0]:
                        for sf_w in [0.0, 0.5]:
                            cfg = replace(base_cfg,
                                rrf_fts=fts_w, rrf_section_vec=sec_w,
                                rrf_page_vec=pv_w, rrf_scoped_vec=sc_w,
                                rrf_scoped_fts=sf_w)
                            r = evaluate(pcs, cfg)
                            candidates.append((cfg, r))

        max_perfect = max(r["perfect"] for _, r in candidates)
        near_ceil = [(c, r) for c, r in candidates if r["perfect"] >= max_perfect - 1]
        near_ceil.sort(key=lambda x: x[1]["f_beta"], reverse=True)

        route_baseline = evaluate(pcs, base_cfg)
        print(f"\n  {route} ({len(pcs)} Qs, recall ceiling={max_perfect}/{len(pcs)}):")
        print(f"    current:  f={base_cfg.rrf_fts} s={base_cfg.rrf_section_vec}"
              f" pv={base_cfg.rrf_page_vec} sc={base_cfg.rrf_scoped_vec} sf={base_cfg.rrf_scoped_fts}"
              f"  F-beta={route_baseline['f_beta']:.4f}  Prec={route_baseline['precision']:.4f}"
              f"  Pages={route_baseline.get('avg_pages',0):.1f}")
        for cfg, r in near_ceil[:5]:
            delta = r["f_beta"] - route_baseline["f_beta"]
            print(f"    f={cfg.rrf_fts} s={cfg.rrf_section_vec} pv={cfg.rrf_page_vec}"
                  f" sc={cfg.rrf_scoped_vec} sf={cfg.rrf_scoped_fts}"
                  f"  F-beta={r['f_beta']:.4f} ({delta:>+.4f})"
                  f"  Prec={r['precision']:.4f}  Perfect={r['perfect']}/{r['total']}"
                  f"  Pages={r.get('avg_pages',0):.1f}")
        best_weights_per_route[route] = near_ceil[0][0]

    # Evaluate combined per-route weights
    w_combined = evaluate_per_route(precomputed, best_weights_per_route, base_cfg)
    print(f"\n  Combined per-route weights:")
    _print_comparison_header()
    _print_comparison_row("baseline", baseline, baseline)
    _print_comparison_row("per-route weights", w_combined, baseline)

    # ==================================================================
    # Part 4: K matrix sweep at k_min=3
    # ==================================================================
    print(f"\n{'='*75}")
    print("PART 4: K MATRIX SWEEP (k_min=3)")
    print(f"{'='*75}")
    tune_k_matrix(precomputed, base_cfg, k_min=3)

    # ==================================================================
    # Part 5: Combined best (per-route weights + per-route n + K=3 matrix)
    # ==================================================================
    print(f"\n{'='*75}")
    print("PART 5: COMBINED CONFIGS")
    print(f"{'='*75}")
    _print_comparison_header()
    _print_comparison_row("baseline", baseline, baseline)
    _print_comparison_row("per-route n", n_combined, baseline)
    _print_comparison_row("per-route weights", w_combined, baseline)
    # per-route weights + per-route n
    wn_route_cfgs = {}
    for route in routes:
        cfg = best_weights_per_route.get(route, base_cfg)
        n_val = best_n_per_route.get(route, base_cfg.k_pages_per_doc)
        wn_route_cfgs[route] = replace(cfg, k_pages_per_doc_by_route={route: n_val})
    wn_combined = evaluate_per_route(precomputed, wn_route_cfgs, base_cfg)
    _print_comparison_row("weights+n", wn_combined, baseline)

    # Show failure investigation for best combined
    print(f"\n  Failure investigation (weights+n):")
    evaluate_per_route(precomputed, wn_route_cfgs, base_cfg, detail=True)


def _print_comparison_header():
    print(f"  {'Config':<24s} {'F-beta':>7s} {'dFb':>7s} {'Prec':>7s} {'dPrec':>7s}"
          f" {'Perfect':>10s} {'Pages':>6s}")
    print("  " + "-" * 75)


def _print_comparison_row(name: str, r: dict, baseline: dict):
    df = r["f_beta"] - baseline["f_beta"]
    dp = r["precision"] - baseline["precision"]
    loss = baseline["perfect"] - r["perfect"]
    marker = " ***" if loss > 1 else (" !" if loss == 1 else "")
    df_str = f"{df:>+7.4f}" if name != "baseline" else f"{'---':>7s}"
    dp_str = f"{dp:>+7.4f}" if name != "baseline" else f"{'---':>7s}"
    print(f"  {name:<24s} {r['f_beta']:>7.4f} {df_str} {r['precision']:>7.4f}"
          f" {dp_str} {r['perfect']:>4d}/{r['total']:<4d}"
          f"  {r.get('avg_pages',0):>6.1f}{marker}")


# ---------------------------------------------------------------------------
# K-limit sweep (corpus_scan_k + search_top_k)
# ---------------------------------------------------------------------------

def sweep_k_limits(precomputed: list[dict], base_cfg: RetrievalConfig | None = None):
    """Sweep corpus_scan_k and search_top_k to find optimal cutoffs."""
    if base_cfg is None:
        base_cfg = RetrievalConfig()

    corpus_scan_pcs = [pc for pc in precomputed if _CORPUS_SCAN_RE.match(pc["question_text"])]
    non_corpus_pcs = [pc for pc in precomputed if not _CORPUS_SCAN_RE.match(pc["question_text"])]

    # ---------------------------------------------------------------
    # Part 1: Corpus scan K sweep (only corpus_scan questions change)
    # ---------------------------------------------------------------
    print(f"\n{'='*75}")
    print(f"CORPUS SCAN K SWEEP ({len(corpus_scan_pcs)} corpus-scan Qs, {len(non_corpus_pcs)} normal)")
    print(f"{'='*75}")

    baseline = evaluate(precomputed, base_cfg)
    cs_baseline = evaluate(corpus_scan_pcs, base_cfg) if corpus_scan_pcs else None

    if corpus_scan_pcs:
        print(f"\n  Corpus-scan questions only:")
        print(f"  {'K':>4s} {'Recall':>7s} {'F-beta':>7s} {'Prec':>7s} {'Perfect':>10s} {'Pages':>6s}")
        print("  " + "-" * 50)
        for k in range(15, 85, 5):
            cfg = replace(base_cfg, corpus_scan_k=k)
            r = evaluate(corpus_scan_pcs, cfg)
            marker = " <-- current" if k == 75 else ""
            print(f"  {k:>4d} {r['recall']:>7.4f} {r['f_beta']:>7.4f} {r['precision']:>7.4f}"
                  f" {r['perfect']:>4d}/{r['total']:<4d}  {r.get('avg_pages',0):>5.1f}{marker}")

        print(f"\n  Full dataset (all Qs, varying only corpus_scan_k):")
        print(f"  {'K':>4s} {'Recall':>7s} {'F-beta':>7s} {'Prec':>7s} {'Perfect':>10s} {'Pages':>6s}")
        print("  " + "-" * 50)
        for k in range(15, 85, 5):
            cfg = replace(base_cfg, corpus_scan_k=k)
            r = evaluate(precomputed, cfg)
            marker = " <-- current" if k == 75 else ""
            print(f"  {k:>4d} {r['recall']:>7.4f} {r['f_beta']:>7.4f} {r['precision']:>7.4f}"
                  f" {r['perfect']:>4d}/{r['total']:<4d}  {r.get('avg_pages',0):>5.1f}{marker}")
    else:
        print("\n  No corpus scan questions found in gold set.")

    # ---------------------------------------------------------------
    # Part 2: search_top_k sweep (truncate raw sources per source)
    # ---------------------------------------------------------------
    print(f"\n{'='*75}")
    print(f"SEARCH TOP-K (BROAD PASS) SWEEP ({len(precomputed)} Qs)")
    print(f"{'='*75}")
    print(f"\n  Truncating pre-collected raw sources to simulate lower SQL LIMIT.")
    print(f"  Precomputed at search_top_k={base_cfg.search_top_k}")
    print(f"\n  {'STK':>4s} {'Recall':>7s} {'F-beta':>7s} {'Prec':>7s} {'Perfect':>10s} {'Pages':>6s}")
    print("  " + "-" * 50)
    for stk in range(15, base_cfg.search_top_k + 15, 5):
        truncated = []
        for pc in precomputed:
            trunc_raw = {src: entries[:stk] for src, entries in pc["raw"].items()}
            truncated.append({**pc, "raw": trunc_raw})
        r = evaluate(truncated, base_cfg)
        marker = " <-- current" if stk == 50 else ""
        print(f"  {stk:>4d} {r['recall']:>7.4f} {r['f_beta']:>7.4f} {r['precision']:>7.4f}"
              f" {r['perfect']:>4d}/{r['total']:<4d}  {r.get('avg_pages',0):>5.1f}{marker}")

    # Also test higher values if precomputed has headroom
    max_raw_len = 0
    for pc in precomputed:
        for entries in pc["raw"].values():
            max_raw_len = max(max_raw_len, len(entries))
    if max_raw_len > base_cfg.search_top_k:
        print(f"\n  Raw sources have up to {max_raw_len} entries (precomputed > search_top_k):")
        for stk in range(base_cfg.search_top_k + 5, min(max_raw_len + 5, 150), 5):
            truncated = []
            for pc in precomputed:
                trunc_raw = {src: entries[:stk] for src, entries in pc["raw"].items()}
                truncated.append({**pc, "raw": trunc_raw})
            r = evaluate(truncated, base_cfg)
            print(f"  {stk:>4d} {r['recall']:>7.4f} {r['f_beta']:>7.4f} {r['precision']:>7.4f}"
                  f" {r['perfect']:>4d}/{r['total']:<4d}  {r.get('avg_pages',0):>5.1f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Tune retrieval weights")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cache/plans.json"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/runtime/warmup/retrieval.sqlite3"))
    parser.add_argument("--ablate", action="store_true", help="Feature ablation")
    parser.add_argument("--tune-weights", action="store_true", help="RRF weight sweep")
    parser.add_argument("--tune-k-matrix", action="store_true", help="K matrix sweep (route × answer_type)")
    parser.add_argument("--sweep-k-limits", action="store_true", help="Sweep corpus_scan_k + search_top_k")
    parser.add_argument("--full", action="store_true", help="weights + ablation + K matrix")
    parser.add_argument("--planner", action="store_true", help="Planner classification report")
    parser.add_argument("--detail", action="store_true", help="Show per-question recall failures")
    parser.add_argument("--breakdown", action="store_true", help="Show per-route/type breakdowns")
    parser.add_argument("--precision", action="store_true", help="Precision optimization analysis")
    parser.add_argument("--k-min", type=int, default=6, help="Minimum K in matrix sweep (default 6)")
    parser.add_argument("--beta", type=float, default=2.5, help="F-beta parameter (default 2.5, higher = more recall-biased)")

    # Individual weight overrides
    parser.add_argument("--rrf-fts", type=float)
    parser.add_argument("--rrf-section-vec", type=float)
    parser.add_argument("--rrf-summary-vec", type=float)
    parser.add_argument("--rrf-article", type=float)
    parser.add_argument("--rrf-scoped-vec", type=float)
    parser.add_argument("--rrf-scoped-fts", type=float)
    parser.add_argument("--bm25-summary", type=float)
    parser.add_argument("--search-top-k", type=int)

    args = parser.parse_args()

    global _TUNE_BETA
    _TUNE_BETA = args.beta
    if args.beta != 2.5:
        print(f"Using beta={args.beta} (recall weight = {args.beta**2:.1f}x precision)")

    if not args.cache.exists():
        print(f"Cache not found: {args.cache}\nRun: python scripts/cache_plans.py")
        sys.exit(1)

    cached = json.loads(args.cache.read_text())
    print(f"Loaded {len(cached)} cached plans+embeddings")

    # Planner report doesn't need precomputation
    if args.planner:
        planner_report(cached)
        if not (args.ablate or args.tune_weights or args.tune_k_matrix or args.full or args.sweep_k_limits):
            return

    searcher = TunableSearcher(args.db)

    # Build last-page cache for last-page injection
    global _last_page_cache, _rescue_searcher
    rows = searcher._q("SELECT doc_id, MAX(page_number) FROM pages GROUP BY doc_id")
    _last_page_cache = {str(r[0]): int(r[1]) for r in rows}

    # For rescue, TunableSearcher has scoped_fts_search + scoped_vector_search
    _rescue_searcher = searcher

    # Precompute at higher search_top_k when sweeping limits (need headroom)
    precompute_cfg = RetrievalConfig()
    if args.sweep_k_limits:
        precompute_cfg = replace(precompute_cfg, search_top_k=100)
    print(f"Pre-computing source lists (search_top_k={precompute_cfg.search_top_k})...",
          end=" ", flush=True)
    precomputed = precompute_sources(cached, searcher, precompute_cfg)
    print(f"done ({len(precomputed)} questions)")

    if args.sweep_k_limits:
        sweep_k_limits(precomputed, replace(RetrievalConfig(), search_top_k=100))
    elif args.full:
        best_cfg = tune_weights(precomputed)
        ablate(precomputed, best_cfg)
        tune_k_matrix(precomputed, best_cfg, k_min=args.k_min)
    elif args.precision:
        precision_analysis(precomputed)
    elif args.ablate:
        ablate(precomputed)
    elif args.tune_weights:
        tune_weights(precomputed)
    elif args.tune_k_matrix:
        tune_k_matrix(precomputed, k_min=args.k_min)
    else:
        cfg = RetrievalConfig()
        if args.rrf_fts is not None: cfg.rrf_fts = args.rrf_fts
        if args.rrf_section_vec is not None: cfg.rrf_section_vec = args.rrf_section_vec
        if args.rrf_summary_vec is not None: cfg.rrf_summary_vec = args.rrf_summary_vec
        if args.rrf_article is not None: cfg.rrf_article = args.rrf_article
        if args.rrf_scoped_vec is not None: cfg.rrf_scoped_vec = args.rrf_scoped_vec
        if args.rrf_scoped_fts is not None: cfg.rrf_scoped_fts = args.rrf_scoped_fts
        if args.bm25_summary is not None: cfg.bm25_retrieval_summary = args.bm25_summary
        if args.search_top_k is not None: cfg.search_top_k = args.search_top_k

        result = evaluate(precomputed, cfg, detail=args.detail)
        print_summary(result)
        if args.breakdown:
            print_breakdowns(result)


if __name__ == "__main__":
    main()

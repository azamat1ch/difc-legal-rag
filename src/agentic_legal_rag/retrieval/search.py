"""Hybrid retrieval: FTS5 + sqlite-vec vector search with RRF fusion.

Queries the ``retrieval.sqlite3`` database built by :mod:`builder`.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import sqlite_vec

from .builder import serialize_float32

if TYPE_CHECKING:
    from ..enrichment.client import IsaacusClient


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    doc_id: str
    page_number: int
    rrf_score: float
    sources: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Case number pattern: "CFI 057/2025", "SCT 295/2025", etc.
_CASE_NUMBER_RE = re.compile(
    r"(?:CFI|SCT|CA|ARB|ENF|DEC|TCD|FRZ)[\s\-/]*\d{2,4}[\-/]\d{4}",
    re.IGNORECASE,
)

# Legal citation pattern: "Article 8(1)", "s.25(1)", "RDC 44.11(1)", "Clause 4(a)(iii)"
_LEGAL_CITATION_RE = re.compile(
    r"""
    (?:Article|Section|Rule|Clause|RDC|Part|s\.)  # prefix keyword
    \s*                                            # optional space
    \d+                                            # main number
    (?:[./]\d+)*                                   # dotted sub-numbers  (44.11)
    (?:\(\d+\)|\([a-z]+\)|\([ivxlc]+\))*          # parenthetical refs  (1)(a)(iii)
    """,
    re.IGNORECASE | re.VERBOSE,
)


def normalize_case_number(raw: str) -> str:
    """Normalize a case number: uppercase, dash→slash, collapse whitespace.

    ``"CFI  057/2025"`` → ``"CFI 057/2025"``
    ``"CFI-069-2024"`` → ``"CFI 069/2024"``
    ``"ENF-022-2023"`` → ``"ENF 022/2023"``
    ``"ARB/031/2025"`` → ``"ARB 031/2025"``
    """
    s = raw.upper().strip()
    # Replace dashes/slashes between prefix and number with space + slash
    s = re.sub(r"^([A-Z]+)[\s\-/]+(\d)", r"\1 \2", s)
    # Replace dash between number and year with slash
    s = re.sub(r"(\d)-(\d{4})$", r"\1/\2", s)
    return re.sub(r"\s+", " ", s)


def sanitize_fts_query(query: str) -> str:
    """Remove FTS5 special chars while preserving legal citations as phrases.

    Uses OR between tokens so long queries don't require every word to match.
    Legal citations become phrase queries (e.g. ``"Article 8 1"``).
    """
    # 1. Extract legal citations and convert to FTS5 phrase queries
    citations: list[str] = []

    def _replace_citation(m: re.Match) -> str:
        raw = m.group(0)
        tokens = re.findall(r"[A-Za-z0-9]+", raw)
        phrase = '"' + " ".join(tokens) + '"'
        citations.append(phrase)
        return f" __CITE{len(citations) - 1}__ "

    replaced = _LEGAL_CITATION_RE.sub(_replace_citation, query)

    # 2. Sanitize the rest: keep only alphanumeric + placeholders
    tokens = re.findall(r"[A-Za-z0-9]+|__CITE\d+__", replaced)

    # 3. Restore citation phrases, join with OR for broad recall
    _FTS5_RESERVED = {"AND", "OR", "NOT", "NEAR"}
    parts: list[str] = []
    for token in tokens:
        if token.startswith("__CITE") and token.endswith("__"):
            idx = int(token[6:-2])
            parts.append(citations[idx])
        elif token.upper() in _FTS5_RESERVED:
            continue  # skip FTS5 keywords — they break syntax
        else:
            parts.append(token)

    if not parts:
        return ""

    return " OR ".join(parts)


def rrf_fuse(
    ranked_lists: list[list[tuple[str, int, float]]],
    k: int = 60,
    weights: list[float] | None = None,
    source_labels: list[str] | None = None,
) -> list[SearchResult]:
    """Reciprocal Rank Fusion.

    Each ``ranked_list`` is ``[(doc_id, page_number, score), ...]`` ordered by
    relevance (best first).

    *k* = 60 is the standard RRF constant.

    *weights*: per-list weight multiplier (default all 1.0).

    *source_labels*: label per ranked list for provenance tracking (default auto-generated).

    For each item at rank *r* (0-based) in list *i*::

        rrf_score += weight_i / (k + r + 1)

    Returns :class:`SearchResult` list sorted by ``rrf_score`` descending.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    if source_labels is None:
        source_labels = [f"list_{i}" for i in range(len(ranked_lists))]

    # (doc_id, page_number) -> {score, sources}
    scores: dict[tuple[str, int], float] = {}
    sources: dict[tuple[str, int], list[str]] = {}

    for list_idx, ranked_list in enumerate(ranked_lists):
        label = source_labels[list_idx] if list_idx < len(source_labels) else f"list_{list_idx}"
        w = weights[list_idx] if list_idx < len(weights) else 1.0
        for rank, (doc_id, page_number, _score) in enumerate(ranked_list):
            key = (doc_id, page_number)
            scores[key] = scores.get(key, 0.0) + w / (k + rank + 1)
            if key not in sources:
                sources[key] = []
            if label not in sources[key]:
                sources[key].append(label)

    results = [
        SearchResult(
            doc_id=doc_id,
            page_number=page_number,
            rrf_score=score,
            sources=sources[(doc_id, page_number)],
        )
        for (doc_id, page_number), score in scores.items()
    ]
    results.sort(key=lambda r: r.rrf_score, reverse=True)
    return results


def _diversify_case_docs(
    results: list[SearchResult],
    case_doc_ids: set[str],
    top_k: int,
    min_per_doc: int,
) -> list[SearchResult]:
    """Ensure each case-matched doc has at least *min_per_doc* pages in output.

    Large documents (100+ pages) can dominate RRF fusion and consume all top-K
    slots, leaving other case-matched docs with zero representation.  This
    function reserves slots for underrepresented docs, displacing the
    lowest-ranked pages from overrepresented docs.
    """
    # Collect best pages per case doc from the entire result list
    best_by_doc: dict[str, list[SearchResult]] = {}
    for r in results:
        if r.doc_id in case_doc_ids:
            best_by_doc.setdefault(r.doc_id, []).append(r)

    # Identify docs that need reserved slots
    top_slice = results[:top_k]
    top_keys: set[tuple[str, int]] = {(r.doc_id, r.page_number) for r in top_slice}
    per_doc_in_top: dict[str, int] = {}
    for r in top_slice:
        if r.doc_id in case_doc_ids:
            per_doc_in_top[r.doc_id] = per_doc_in_top.get(r.doc_id, 0) + 1

    # Collect pages that must be promoted into top-K
    promoted: list[SearchResult] = []
    promoted_keys: set[tuple[str, int]] = set()
    for doc_id in case_doc_ids:
        existing = per_doc_in_top.get(doc_id, 0)
        if existing >= min_per_doc:
            continue
        needed = min_per_doc - existing
        for r in best_by_doc.get(doc_id, []):
            key = (r.doc_id, r.page_number)
            if key not in top_keys and key not in promoted_keys:
                promoted.append(r)
                promoted_keys.add(key)
                if len(promoted_keys) >= needed:
                    break

    if not promoted:
        return results

    # Build output: take top_slice, append promoted, remove lowest-scored to
    # maintain size, keeping promoted pages safe from eviction.
    merged = list(top_slice) + promoted
    # De-duplicate (shouldn't happen, but be safe)
    seen: set[tuple[str, int]] = set()
    deduped: list[SearchResult] = []
    for r in merged:
        key = (r.doc_id, r.page_number)
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    # Evict lowest-scoring pages (that aren't promoted) to get back to top_k
    if len(deduped) > top_k:
        # Sort by score, mark promoted as unevictable
        scored = [(r, (r.doc_id, r.page_number) in promoted_keys) for r in deduped]
        # Separate unevictable (promoted) and evictable
        unevictable = [r for r, is_promoted in scored if is_promoted]
        evictable = [r for r, is_promoted in scored if not is_promoted]
        evictable.sort(key=lambda r: r.rrf_score, reverse=True)
        # Keep top (top_k - len(unevictable)) evictable results
        keep_count = top_k - len(unevictable)
        kept = evictable[:keep_count] + unevictable
        kept.sort(key=lambda r: r.rrf_score, reverse=True)
        deduped = kept

    # Append remaining results beyond top_k (excluding promoted)
    remaining = [r for r in results[top_k:] if (r.doc_id, r.page_number) not in promoted_keys]
    return deduped + remaining


def rescue_target_doc_pages(
    results: list[SearchResult],
    target_doc_ids: set[str],
    searcher: "HybridSearcher",
    query: str,
    query_embedding: list[float],
    top_k: int,
    min_pages: int = 2,
) -> list[SearchResult]:
    """Promote underrepresented target-doc pages in the top slice.

    After RRF fusion, if target docs have fewer than *min_pages* in the
    top-K, run scoped searches to find better candidates and evict the
    lowest non-target pages.  One-way safe: never removes target-doc pages,
    never filters global results.
    """
    top_slice = results[:top_k]
    target_in_slice = [r for r in top_slice if r.doc_id in target_doc_ids]
    if len(target_in_slice) >= min_pages:
        return results  # already well-represented

    existing_keys = {(r.doc_id, r.page_number) for r in top_slice}
    rescue: list[SearchResult] = []
    seen_rescue: set[tuple[str, int]] = set()

    # scoped_fts returns (doc_id, page_number, bm25_score) ordered ascending
    # (lower bm25 = better match). Convert to rank-based RRF-like scores.
    fts_results = searcher.scoped_fts_search(query, target_doc_ids, limit=top_k)
    for rank, (doc_id, page_number, _bm25) in enumerate(fts_results):
        key = (doc_id, page_number)
        if key not in existing_keys and key not in seen_rescue:
            seen_rescue.add(key)
            rescue.append(SearchResult(
                doc_id=doc_id, page_number=page_number,
                rrf_score=1.0 / (60 + rank + 1),  # RRF-style from local rank
                sources=["rescue_fts"],
            ))

    # scoped_vec returns (doc_id, page_number, distance) ordered ascending
    vec_results = searcher.scoped_vector_search(query_embedding, target_doc_ids)
    for rank, (doc_id, page_number, _distance) in enumerate(vec_results):
        key = (doc_id, page_number)
        if key not in existing_keys and key not in seen_rescue:
            seen_rescue.add(key)
            rescue.append(SearchResult(
                doc_id=doc_id, page_number=page_number,
                rrf_score=1.0 / (60 + rank + 1),  # RRF-style from local rank
                sources=["rescue_vec"],
            ))

    if not rescue:
        return results

    rescue.sort(key=lambda r: r.rrf_score, reverse=True)
    needed = min_pages - len(target_in_slice)
    to_add = rescue[:needed]

    # Evict lowest-scoring non-target pages
    non_target = sorted(
        [r for r in top_slice if r.doc_id not in target_doc_ids],
        key=lambda r: r.rrf_score,
    )
    evict_count = min(len(to_add), len(non_target))
    evict_set = {(r.doc_id, r.page_number) for r in non_target[:evict_count]}

    new_top = [r for r in top_slice if (r.doc_id, r.page_number) not in evict_set]
    new_top.extend(to_add[:evict_count])
    new_top.sort(key=lambda r: r.rrf_score, reverse=True)

    return new_top + results[top_k:]


# ---------------------------------------------------------------------------
# HybridSearcher
# ---------------------------------------------------------------------------

class HybridSearcher:
    """Queries the retrieval database with hybrid FTS5 + vector search."""

    def __init__(self, db_path: Path, isaacus_client: "IsaacusClient") -> None:
        """Open the database and load the sqlite-vec extension."""
        self._db_path = db_path
        self._client = isaacus_client
        self._local = threading.local()
        self._search_pool = ThreadPoolExecutor(max_workers=4)
        self._case_index = self._build_case_index()
        self._has_article_index = self._table_exists("article_index")
        self._has_page_embeddings = self._table_exists("page_embeddings")
        self._has_summary_vectors = self._table_exists("summary_vectors")

    def _get_conn(self) -> sqlite3.Connection:
        """Get or create a thread-local database connection."""
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            self._local.conn = conn
        return conn

    def _query(self, sql: str, params: tuple = ()) -> list:
        """Thread-safe DB query — uses per-thread connections."""
        return self._get_conn().execute(sql, params).fetchall()

    def _query_one(self, sql: str, params: tuple = ()):
        """Thread-safe single-row query."""
        return self._get_conn().execute(sql, params).fetchone()

    def _table_exists(self, table_name: str) -> bool:
        """Check if a table exists in the database."""
        row = self._query_one(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?",
            (table_name,),
        )
        return row is not None

    def close(self) -> None:
        self._search_pool.shutdown(wait=False)
        conn = getattr(self._local, 'conn', None)
        if conn:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------
    # Case number index
    # ------------------------------------------------------------------

    def _build_case_index(self) -> dict[str, list[str]]:
        """Build case_number → [doc_id] mapping from all pages.

        Scans every page for case number patterns like
        ``CFI 057/2025``, ``SCT 295/2025``, etc.
        """
        rows = self._query("SELECT doc_id, plain_text FROM pages")

        index: dict[str, list[str]] = {}
        for doc_id, text in rows:
            for m in _CASE_NUMBER_RE.finditer(text or ""):
                cn = normalize_case_number(m.group(0))
                if cn not in index:
                    index[cn] = []
                if doc_id not in index[cn]:
                    index[cn].append(doc_id)
        return index

    def case_number_lookup(self, query: str) -> list[tuple[str, int, float]]:
        """Extract case numbers from *query* and return all pages from matching docs.

        Returns ``[(doc_id, page_number, rank_score), ...]`` ordered by
        page number within each doc. Used as an additional RRF source.
        """
        matches = _CASE_NUMBER_RE.findall(query)
        if not matches:
            return []

        doc_ids: list[str] = []
        seen: set[str] = set()
        for m in matches:
            cn = normalize_case_number(m)
            for doc_id in self._case_index.get(cn, []):
                if doc_id not in seen:
                    seen.add(doc_id)
                    doc_ids.append(doc_id)

        if not doc_ids:
            return []

        placeholders = ",".join(["?"] * len(doc_ids))
        rows = self._query(
            f"""SELECT doc_id, page_number
                FROM pages
                WHERE doc_id IN ({placeholders})
                ORDER BY doc_id, page_number""",
            tuple(doc_ids),
        )

        # Flat scoring — all pages equally relevant for case-matched docs
        return [(str(r[0]), int(r[1]), 1.0) for r in rows]

    # ------------------------------------------------------------------
    # Entity name lookup (FTS over entity_registry)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Article reference lookup
    # ------------------------------------------------------------------

    def article_lookup(
        self, query: str, scope_doc_ids: set[str] | None = None,
    ) -> list[tuple[str, int, float]]:
        """Look up article references from the query in the article_index.

        When *scope_doc_ids* is provided, only returns pages from those docs
        (avoids "Article 8" in Operating Law matching Employment Law).

        Returns matching (doc_id, page_number) pairs scored by match quality.
        """
        if not self._has_article_index:
            return []

        citations = _LEGAL_CITATION_RE.findall(query)
        if not citations:
            return []

        from .indexes import normalize_article_ref

        normalized = list(dict.fromkeys(normalize_article_ref(c) for c in citations))
        placeholders = ",".join(["?"] * len(normalized))

        if scope_doc_ids:
            doc_placeholders = ",".join(["?"] * len(scope_doc_ids))
            rows = self._query(
                f"SELECT doc_id, page_number FROM article_index "
                f"WHERE article_ref IN ({placeholders}) AND doc_id IN ({doc_placeholders})",
                tuple(normalized + list(scope_doc_ids)),
            )
        else:
            rows = self._query(
                f"SELECT doc_id, page_number FROM article_index WHERE article_ref IN ({placeholders})",
                tuple(normalized),
            )

        seen: set[tuple[str, int]] = set()
        results: list[tuple[str, int, float]] = []
        for r in rows:
            key = (str(r[0]), int(r[1]))
            if key not in seen:
                seen.add(key)
                results.append((key[0], key[1], 1.0))

        return results

    # ------------------------------------------------------------------
    # Scoped search (within case-matched documents)
    # ------------------------------------------------------------------

    def scoped_vector_search(
        self, query_embedding: list[float], doc_ids: set[str], limit: int = 50,
    ) -> list[tuple[str, int, float]]:
        """Brute-force cosine search within specific doc_ids using page_embeddings table.

        Returns [(doc_id, page_number, distance), ...] sorted by distance ascending.
        """
        if not self._has_page_embeddings or not doc_ids:
            return []

        query_bytes = serialize_float32(query_embedding)
        placeholders = ",".join(["?"] * len(doc_ids))
        params = (query_bytes, *doc_ids, limit)

        rows = self._query(
            f"""SELECT doc_id, page_number, vec_distance_cosine(embedding, ?) AS distance
                FROM page_embeddings
                WHERE doc_id IN ({placeholders})
                ORDER BY distance ASC
                LIMIT ?""",
            params,
        )

        return [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

    def scoped_fts_search(
        self, query: str, doc_ids: set[str], limit: int = 50,
    ) -> list[tuple[str, int, float]]:
        """FTS5 search scoped to specific doc_ids, with case numbers stripped from query.

        Returns [(doc_id, page_number, score), ...].
        """
        if not doc_ids:
            return []

        # Strip case number tokens — doc_id filter already handles case scoping,
        # so BM25 can rank by topic relevance instead.
        stripped = _CASE_NUMBER_RE.sub("", query)
        cleaned = sanitize_fts_query(stripped)
        if not cleaned:
            return []

        placeholders = ",".join(["?"] * len(doc_ids))
        params = (cleaned, *doc_ids, limit)

        rows = self._query(
            f"""SELECT p.doc_id, p.page_number,
                       bm25(pages_fts, 1.0, 2.0, 1.5, 2.0, 1.5) AS score
                FROM pages_fts
                JOIN pages p ON p.rowid = pages_fts.rowid
                WHERE pages_fts MATCH ? AND p.doc_id IN ({placeholders})
                ORDER BY score
                LIMIT ?""",
            params,
        )

        return [(str(r[0]), int(r[1]), float(r[2])) for r in rows]

    # ------------------------------------------------------------------
    # Lightweight FTS-only search (no embedding calls)
    # ------------------------------------------------------------------

    def search_fts_and_lookups(self, query: str, top_k: int = 45) -> list[SearchResult]:
        """Lightweight search: FTS5 + case_lookup + article_lookup only (no embedding calls).

        Used for decomposition sub-queries where terms are specific enough
        that vector similarity isn't needed.
        """
        fts_results = self.fts_search(query, limit=top_k)
        fts_list: list[tuple[str, int, float]] = [
            (doc_id, page_number, score)
            for _rowid, doc_id, page_number, score in fts_results
        ]

        case_list = self.case_number_lookup(query)
        article_list = self.article_lookup(query)

        ranked_lists = [fts_list]
        weights = [1.0]
        if case_list:
            ranked_lists.append(case_list)
            weights.append(3.0)
        if article_list:
            ranked_lists.append(article_list)
            weights.append(1.0)  # tuned (was 3.0)

        results = rrf_fuse(ranked_lists, weights=weights)
        return results[:top_k]

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 45,
               scope_doc_ids: set[str] | None = None,
               query_embedding: list[float] | None = None) -> list[SearchResult]:
        """Run hybrid search: FTS5 + page vectors + section vectors + entity indexes.

        Args:
            scope_doc_ids: If provided, used for scoped search (FTS + vectors
                within these docs). Overrides internal case-number detection.
            query_embedding: Pre-computed embedding. If provided, skips the
                embed API call (useful for parallelizing embed with other work).

        Returns merged results via RRF fusion.
        """
        # Determine case scope before launching parallel queries
        case_doc_ids: set[str] | None = scope_doc_ids
        if case_doc_ids is None:
            case_matches = _CASE_NUMBER_RE.findall(query)
            if case_matches:
                case_doc_ids = set()
                for m in case_matches:
                    cn = normalize_case_number(m)
                    for did in self._case_index.get(cn, []):
                        case_doc_ids.add(did)
                if not case_doc_ids:
                    case_doc_ids = None

        # Launch FTS immediately (doesn't need embedding)
        fts_fut = self._search_pool.submit(self.fts_search, query, top_k)

        # Embed query if not pre-computed (overlaps with FTS)
        if query_embedding is None:
            query_embedding = self._client.embed_query(query)

        # Launch vector searches + lookups in parallel
        sec_fut = self._search_pool.submit(
            self.vector_search_sections, query_embedding, top_k)
        page_fut = self._search_pool.submit(
            self.vector_search_pages, query_embedding, top_k)
        art_fut = self._search_pool.submit(
            self.article_lookup, query, case_doc_ids)
        scoped_fut = None
        if case_doc_ids:
            scoped_fut = self._search_pool.submit(
                self.scoped_vector_search, query_embedding, case_doc_ids)

        # Collect FTS results
        fts_results = fts_fut.result()
        fts_list: list[tuple[str, int, float]] = [
            (doc_id, page_number, score)
            for _rowid, doc_id, page_number, score in fts_results
        ]

        # Collect section vector results -> expand to pages
        section_vec_results = sec_fut.result()
        section_vec_list: list[tuple[str, int, float]] = []
        seen_section_pages: set[tuple[str, int]] = set()
        for _rowid, doc_id, page_numbers, distance in section_vec_results:
            for pn in page_numbers:
                key = (doc_id, pn)
                if key not in seen_section_pages:
                    seen_section_pages.add(key)
                    section_vec_list.append((doc_id, pn, distance))

        # Collect page vector results
        page_vec_results = page_fut.result()
        page_vec_list: list[tuple[str, int, float]] = [
            (doc_id, page_number, distance)
            for _rowid, doc_id, page_number, distance in page_vec_results
        ]

        # Collect article lookup
        article_list = art_fut.result()

        # RRF fusion (weights from 4th tuning run)
        ranked_lists = [fts_list, section_vec_list]
        weights = [0.5, 0.5]  # fts=0.5, section_vec=0.5
        labels = ["fts", "section_vec"]
        if page_vec_list:
            ranked_lists.append(page_vec_list)
            weights.append(0.5)  # page_vec=0.5
            labels.append("page_vec")
        if article_list:
            ranked_lists.append(article_list)
            weights.append(1.0)
            labels.append("article")

        # Collect scoped vector search
        if scoped_fut is not None:
            scoped_vec = scoped_fut.result()
            if scoped_vec:
                ranked_lists.append(scoped_vec)
                weights.append(1.0)  # scoped_vec=1.0
                labels.append("scoped_vec")

        results = rrf_fuse(ranked_lists, weights=weights, source_labels=labels)

        # Diversity guarantee: ensure each case-matched doc has at least
        # MIN_PAGES_PER_CASE_DOC pages in the output.
        # Skip when caller provided scope_doc_ids — pipeline handles diversity.
        if scope_doc_ids is None and case_doc_ids and len(case_doc_ids) > 1:
            MIN_PAGES_PER_CASE_DOC = 3
            results = _diversify_case_docs(
                results, case_doc_ids, top_k, MIN_PAGES_PER_CASE_DOC,
            )

        return results[:top_k]

    # ------------------------------------------------------------------
    # FTS5 search
    # ------------------------------------------------------------------

    def fts_search(
        self, query: str, limit: int = 50,
    ) -> list[tuple[int, str, int, float]]:
        """BM25 search across enriched FTS5 columns.

        Column weights: search_text=1.0, entity_names=2.0, aliases=1.5,
        retrieval_summary=2.0, article_references=1.5

        Returns ``[(rowid, doc_id, page_number, score), ...]``
        """
        cleaned = sanitize_fts_query(query)
        if not cleaned:
            return []

        rows = self._query(
            """
            SELECT
                p.rowid,
                p.doc_id,
                p.page_number,
                bm25(pages_fts, 1.0, 2.0, 1.5, 2.0, 1.5) AS score
            FROM pages_fts
            JOIN pages p ON p.rowid = pages_fts.rowid
            WHERE pages_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (cleaned, limit),
        )

        return [(int(r[0]), str(r[1]), int(r[2]), float(r[3])) for r in rows]

    # ------------------------------------------------------------------
    # Vector search
    # ------------------------------------------------------------------

    def vector_search_pages(
        self, query_embedding: list[float], limit: int = 50,
    ) -> list[tuple[int, str, int, float]]:
        """Cosine similarity search on page_vectors.

        Returns ``[(page_rowid, doc_id, page_number, distance), ...]``
        """
        query_bytes = serialize_float32(query_embedding)

        rows = self._query(
            """
            SELECT
                pv.page_rowid,
                p.doc_id,
                p.page_number,
                pv.distance
            FROM page_vectors pv
            JOIN pages p ON p.rowid = pv.page_rowid
            WHERE pv.embedding MATCH ?
                AND k = ?
            ORDER BY pv.distance
            """,
            (query_bytes, limit),
        )

        return [(int(r[0]), str(r[1]), int(r[2]), float(r[3])) for r in rows]

    def vector_search_sections(
        self, query_embedding: list[float], limit: int = 50,
    ) -> list[tuple[int, str, list[int], float]]:
        """Cosine similarity search on block_vectors.

        Returns ``[(section_rowid, doc_id, page_numbers, distance), ...]``
        """
        query_bytes = serialize_float32(query_embedding)

        rows = self._query(
            """
            SELECT
                bv.section_rowid,
                s.doc_id,
                s.page_numbers_json,
                bv.distance
            FROM block_vectors bv
            JOIN sections s ON s.rowid = bv.section_rowid
            WHERE bv.embedding MATCH ?
                AND k = ?
            ORDER BY bv.distance
            """,
            (query_bytes, limit),
        )

        results: list[tuple[int, str, list[int], float]] = []
        for r in rows:
            page_numbers = json.loads(r[2]) if r[2] else []
            results.append((int(r[0]), str(r[1]), page_numbers, float(r[3])))
        return results

    # ------------------------------------------------------------------
    # Summary vector search
    # ------------------------------------------------------------------

    def vector_search_summaries(
        self, query_embedding: list[float], limit: int = 50,
    ) -> list[tuple[int, str, int, float]]:
        """Cosine similarity search on summary_vectors.

        Returns ``[(page_rowid, doc_id, page_number, distance), ...]``
        """
        if not self._has_summary_vectors:
            return []

        query_bytes = serialize_float32(query_embedding)

        rows = self._query(
            """
            SELECT
                sv.page_rowid,
                p.doc_id,
                p.page_number,
                sv.distance
            FROM summary_vectors sv
            JOIN pages p ON p.rowid = sv.page_rowid
            WHERE sv.embedding MATCH ?
                AND k = ?
            ORDER BY sv.distance
            """,
            (query_bytes, limit),
        )

        return [(int(r[0]), str(r[1]), int(r[2]), float(r[3])) for r in rows]

    # ------------------------------------------------------------------
    # Page text retrieval
    # ------------------------------------------------------------------

    def get_pages_text(
        self, page_refs: list[tuple[str, int]],
    ) -> list[tuple[str, int, str, str]]:
        """Batch fetch page texts in a single query.

        Returns ``[(doc_id, page_number, plain_text, markdown), ...]``
        in the same order as *page_refs*.
        """
        if not page_refs:
            return []

        placeholders = ",".join(["(?,?)"] * len(page_refs))
        params: list[str | int] = []
        for doc_id, pn in page_refs:
            params.extend([doc_id, pn])

        rows = self._query(
            f"""SELECT doc_id, page_number, plain_text, markdown
                FROM pages
                WHERE (doc_id, page_number) IN (VALUES {placeholders})""",
            tuple(params),
        )

        lookup = {(str(r[0]), int(r[1])): (str(r[2]), str(r[3])) for r in rows}

        return [
            (doc_id, pn, *lookup.get((doc_id, pn), ("", "")))
            for doc_id, pn in page_refs
        ]

    def get_last_page_numbers(self, doc_ids: set[str]) -> dict[str, int]:
        """Return {doc_id: max_page_number} for given documents."""
        if not doc_ids:
            return {}
        placeholders = ",".join(["?"] * len(doc_ids))
        rows = self._query(
            f"SELECT doc_id, MAX(page_number) FROM pages "
            f"WHERE doc_id IN ({placeholders}) GROUP BY doc_id",
            tuple(doc_ids),
        )
        return {str(r[0]): int(r[1]) for r in rows}

    def get_pages_with_meta(
        self, page_refs: list[tuple[str, int]],
    ) -> list[dict]:
        """Batch fetch page texts with metadata for LLM context.

        Returns list of dicts with keys: doc_id, page_number, plain_text,
        markdown, retrieval_summary, doc_type, title, total_pages.
        """
        if not page_refs:
            return []

        placeholders = ",".join(["(?,?)"] * len(page_refs))
        params: list[str | int] = []
        for doc_id, pn in page_refs:
            params.extend([doc_id, pn])

        rows = self._query(
            f"""SELECT p.doc_id, p.page_number, p.plain_text, p.markdown,
                       p.doc_type, p.title, tp.total_pages, p.retrieval_summary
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
            lookup[(str(r[0]), int(r[1]))] = {
                "doc_id": str(r[0]),
                "page_number": int(r[1]),
                "plain_text": str(r[2]),
                "markdown": str(r[3]),
                "doc_type": str(r[4]) if r[4] else None,
                "title": str(r[5]) if r[5] else None,
                "total_pages": int(r[6]) if r[6] else None,
                "retrieval_summary": str(r[7]) if r[7] else "",
            }

        empty = {"doc_id": "", "page_number": 0, "plain_text": "", "markdown": "",
                 "doc_type": None, "title": None, "total_pages": None,
                 "retrieval_summary": ""}
        return [lookup.get((doc_id, pn), {**empty, "doc_id": doc_id, "page_number": pn})
                for doc_id, pn in page_refs]

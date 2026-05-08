"""Pass 4: Build corpus entity indexes from compiled metadata.

Creates 5 indexes in the retrieval DB:

1. party_to_docs — party names → doc_id (via entity_registry)
2. judge_to_docs — judge names → doc_id (via entity_registry)
3. term_to_docs — defined terms → doc_id (via entity_registry)
4. entity_fts — FTS over all entity names (fuzzy matching)
5. article_to_pages — article ref → (doc_id, page_number) (via article_index)

(case_to_docs is built separately in HybridSearcher._build_case_index)
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .builder import discover_compiled_docs, load_compiled_doc_meta, load_compiled_pages


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_ENTITY_INDEX_DDL = """\
CREATE TABLE IF NOT EXISTS entity_registry (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    entity_name TEXT NOT NULL,
    name_normalized TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_role TEXT DEFAULT ''
);

CREATE VIRTUAL TABLE IF NOT EXISTS entity_fts USING fts5(
    entity_name,
    name_normalized,
    content=entity_registry,
    content_rowid=rowid,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS article_index (
    doc_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    article_ref TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_article_ref ON article_index(article_ref);
"""


# Common corporate suffixes to strip for fuzzy matching
_CORP_SUFFIXES = re.compile(
    r"\b(?:LLC|L\.?L\.?C\.?|LTD|PLC|DMCC|INC|CORP|CO|FZE|FZC|FZCO|FZ-LLC|S\.?A\.?|GMBH|"
    r"LIMITED|INCORPORATED|COMPANY|CORPORATION)\b\.?",
    re.IGNORECASE,
)


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name: strip corporate suffixes, collapse whitespace, lowercase.

    ``"ARIA COMMODITIES DMCC"`` → ``"aria commodities"``
    """
    stripped = _CORP_SUFFIXES.sub("", name)
    return re.sub(r"\s+", " ", stripped.strip()).lower()


def normalize_article_ref(ref: str) -> str:
    """Normalize an article reference: collapse whitespace, lowercase.

    ``"Article  8(1)"`` → ``"article 8(1)"``
    """
    return re.sub(r"\s+", " ", ref.strip()).lower()


# ---------------------------------------------------------------------------
# Index builders
# ---------------------------------------------------------------------------

def build_entity_indexes(
    db: sqlite3.Connection,
    compiled_dir: Path,
) -> dict:
    """Build entity_registry + entity_fts + article_index tables.

    Returns summary dict with counts.
    """
    # Create tables
    db.executescript(_ENTITY_INDEX_DDL)

    doc_ids = discover_compiled_docs(compiled_dir)
    if not doc_ids:
        return {"entities": 0, "articles": 0, "documents": 0}

    entity_count = 0
    article_count = 0

    for doc_id in doc_ids:
        meta = load_compiled_doc_meta(compiled_dir, doc_id)

        # --- Entity registry: parties + judges ---
        parties = meta.get("parties") or []
        for party in parties:
            name = party.get("name", "").strip()
            role = party.get("role", "")
            ptype = party.get("type", "")
            if not name:
                continue

            db.execute(
                "INSERT INTO entity_registry (doc_id, entity_name, name_normalized, entity_type, entity_role) "
                "VALUES (?, ?, ?, ?, ?)",
                (doc_id, name, normalize_entity_name(name), ptype, role),
            )
            entity_count += 1

        judges = meta.get("judges") or []
        for judge_name in judges:
            if not judge_name or not isinstance(judge_name, str):
                continue
            jname = judge_name.strip()
            db.execute(
                "INSERT INTO entity_registry (doc_id, entity_name, name_normalized, entity_type, entity_role) "
                "VALUES (?, ?, ?, ?, ?)",
                (doc_id, jname, normalize_entity_name(jname), "judge", "judge"),
            )
            entity_count += 1

        # --- Entity registry: defined terms ---
        defined_terms = meta.get("defined_terms") or []
        for term in defined_terms:
            name = term.get("name", "").strip() if isinstance(term, dict) else ""
            if not name:
                continue
            db.execute(
                "INSERT INTO entity_registry (doc_id, entity_name, name_normalized, entity_type, entity_role) "
                "VALUES (?, ?, ?, ?, ?)",
                (doc_id, name, normalize_entity_name(name), "term", "defined_term"),
            )
            entity_count += 1

        # --- Article index: from page-level article_references ---
        pages = load_compiled_pages(compiled_dir, doc_id)
        article_rows: list[tuple[str, int, str]] = []
        for page in pages:
            arefs = page.get("article_references") or []
            pn = page.get("page_number", 1)
            for ref in arefs:
                if ref and isinstance(ref, str):
                    article_rows.append((doc_id, pn, normalize_article_ref(ref)))
        if article_rows:
            db.executemany(
                "INSERT INTO article_index (doc_id, page_number, article_ref) VALUES (?, ?, ?)",
                article_rows,
            )
            article_count += len(article_rows)

    # Populate entity FTS (both original and normalized names for broad matching)
    db.execute(
        "INSERT INTO entity_fts(rowid, entity_name, name_normalized) "
        "SELECT rowid, entity_name, name_normalized FROM entity_registry"
    )
    db.commit()

    return {
        "entities": entity_count,
        "articles": article_count,
        "documents": len(doc_ids),
    }

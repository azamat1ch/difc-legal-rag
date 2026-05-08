"""Retrieval DB Builder.

Builds a single ``retrieval.sqlite3`` database from the compiled/ directory
(output of Pass 1 normalize + Pass 2 enrich).  The database contains:

1. A ``pages`` table with all enriched page data
2. A ``sections`` table with section data
3. An FTS5 virtual table for keyword search (multi-column, Porter stemming)
4. sqlite-vec virtual tables for dense vector search (page + section block vectors)
"""

from __future__ import annotations

import json
import re
import sqlite3
import struct
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import sqlite_vec

if TYPE_CHECKING:
    from ..enrichment.client import IsaacusClient

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_SCHEMA_DDL = """\
CREATE TABLE IF NOT EXISTS pages (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    plain_text TEXT NOT NULL,
    markdown TEXT NOT NULL,
    search_text TEXT NOT NULL,
    doc_type TEXT,
    page_role TEXT,
    concept_tags_json TEXT DEFAULT '[]',
    has_monetary_amounts INTEGER DEFAULT 0,
    has_dates INTEGER DEFAULT 0,
    has_definitions INTEGER DEFAULT 0,
    contextual_prefix TEXT DEFAULT '',
    retrieval_summary TEXT DEFAULT '',
    entity_names TEXT DEFAULT '',
    aliases TEXT DEFAULT '',
    article_references TEXT DEFAULT '',
    title TEXT DEFAULT '',
    UNIQUE(doc_id, page_number)
);

CREATE TABLE IF NOT EXISTS sections (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    heading_text TEXT DEFAULT '',
    section_path TEXT DEFAULT '',
    page_numbers_json TEXT NOT NULL,
    markdown TEXT NOT NULL,
    block_types_json TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
    search_text,
    entity_names,
    aliases,
    retrieval_summary,
    article_references,
    content=pages,
    content_rowid=rowid,
    tokenize='porter unicode61'
);
"""

_VEC_DDL_TEMPLATE = """\
CREATE VIRTUAL TABLE IF NOT EXISTS page_vectors USING vec0(
    page_rowid INTEGER PRIMARY KEY,
    embedding float[{dim}]
);

CREATE VIRTUAL TABLE IF NOT EXISTS block_vectors USING vec0(
    section_rowid INTEGER PRIMARY KEY,
    embedding float[{dim}]
);
"""

_PAGE_EMBEDDINGS_DDL = """\
CREATE TABLE IF NOT EXISTS page_embeddings (
    rowid INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_page_embeddings_doc ON page_embeddings(doc_id);
"""

_SUMMARY_EMBEDDINGS_DDL = """\
CREATE TABLE IF NOT EXISTS summary_embeddings (
    rowid INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summary_embeddings_doc ON summary_embeddings(doc_id);
"""

_LAW_TITLE_INDEX_DDL = """\
CREATE TABLE IF NOT EXISTS law_title_index (
    pattern TEXT NOT NULL,
    doc_id TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def serialize_float32(vector: list[float]) -> bytes:
    """Serialize a float vector to bytes for sqlite-vec."""
    return struct.pack(f"{len(vector)}f", *vector)


# ---------------------------------------------------------------------------
# Compiled data loaders
# ---------------------------------------------------------------------------

def discover_compiled_docs(compiled_dir: Path) -> list[str]:
    """Find all doc_ids that have compiled data (have document.json)."""
    doc_ids: list[str] = []
    if not compiled_dir.is_dir():
        return doc_ids
    for child in sorted(compiled_dir.iterdir()):
        if child.is_dir() and (child / "document.json").exists():
            doc_ids.append(child.name)
    return doc_ids


def load_compiled_doc_meta(compiled_dir: Path, doc_id: str) -> dict:
    """Load document.json for a document."""
    doc_path = compiled_dir / doc_id / "document.json"
    return json.loads(doc_path.read_text(encoding="utf-8"))


def load_compiled_pages(compiled_dir: Path, doc_id: str) -> list[dict]:
    """Load all pages/{n}.json for a document.  Return list of page dicts."""
    pages_dir = compiled_dir / doc_id / "pages"
    if not pages_dir.is_dir():
        return []
    pages: list[dict] = []
    for page_path in sorted(pages_dir.glob("*.json"), key=lambda p: int(p.stem)):
        pages.append(json.loads(page_path.read_text(encoding="utf-8")))
    return pages


def load_compiled_sections(compiled_dir: Path, doc_id: str) -> list[dict]:
    """Load sections.json for a document."""
    sections_path = compiled_dir / doc_id / "sections.json"
    if not sections_path.exists():
        return []
    return json.loads(sections_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Page data extraction helpers
# ---------------------------------------------------------------------------

def _extract_entity_names(page: dict) -> str:
    """Join all entity names from page's ``entities`` field."""
    entities = page.get("entities")
    if not entities or not isinstance(entities, list):
        return ""
    names: list[str] = []
    for ent in entities:
        if isinstance(ent, dict):
            name = ent.get("name") or ent.get("text") or ""
            if name:
                names.append(str(name))
    return " ".join(names)


def _extract_concept_tags_json(page: dict) -> str:
    """JSON array of concept labels from page's concept_tags dict."""
    tags = page.get("concept_tags")
    if not tags or not isinstance(tags, dict):
        return "[]"
    return json.dumps(list(tags.keys()), ensure_ascii=False)


def _has_concept_tag(page: dict, tag: str) -> int:
    """Return 1 if ``tag`` appears in concept_tags keys, else 0."""
    tags = page.get("concept_tags")
    if not tags or not isinstance(tags, dict):
        return 0
    return 1 if tag in tags else 0


def _has_date_entities(page: dict) -> int:
    """Return 1 if page has any entities with type containing 'date'.

    Checks both ``entity_type`` (ILGS enricher output) and ``type``
    (legacy/test format) so the function works with real enriched data
    and existing test fixtures.
    """
    entities = page.get("entities")
    if not entities or not isinstance(entities, list):
        return 0
    for ent in entities:
        if isinstance(ent, dict):
            ent_type = str(ent.get("entity_type") or ent.get("type") or "").lower()
            if "date" in ent_type:
                return 1
    return 0


def _join_list_field(page: dict, field: str) -> str:
    """Join a list[str] field to a single space-separated string."""
    value = page.get(field)
    if not value:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value if v)
    return str(value)


# ---------------------------------------------------------------------------
# Alias generation from entity_registry
# ---------------------------------------------------------------------------

# Suffixes stripped to generate short aliases for corporate entities
_ALIAS_CORP_SUFFIXES = re.compile(
    r"\b(?:LLC|L\.?L\.?C\.?|LTD|PLC|DMCC|INC|CORP|CO|FZE|FZC|FZCO|FZ-LLC|"
    r"S\.?A\.?|GMBH|LLP|L\.?L\.?P\.?|"
    r"LIMITED|INCORPORATED|COMPANY|CORPORATION|"
    r"LIMITED\s+LIABILITY\s+COMPANY)\b\.?",
    re.IGNORECASE,
)

_SUFFIX_EXPANSIONS: dict[str, str] = {
    "LLC": "Limited Liability Company",
    "L.L.C": "Limited Liability Company",
    "L.L.C.": "Limited Liability Company",
    "LTD": "Limited",
    "LTD.": "Limited",
    "PLC": "Public Limited Company",
    "INC": "Incorporated",
    "INC.": "Incorporated",
    "CORP": "Corporation",
    "CORP.": "Corporation",
    "LLP": "Limited Liability Partnership",
    "L.L.P": "Limited Liability Partnership",
    "L.L.P.": "Limited Liability Partnership",
    "GMBH": "Gesellschaft mit beschraenkter Haftung",
}


def _generate_entity_aliases(name: str, entity_type: str) -> list[str]:
    """Generate search aliases for a single entity.

    Returns a list of alias strings (may be empty).
    """
    aliases: list[str] = []
    name = name.strip()
    if not name:
        return aliases

    etype = entity_type.lower()

    if etype in ("person", "judge") or etype == "":
        # Person names: "John Smith" -> "Smith", "J. Smith"
        parts = name.split()
        if len(parts) >= 2:
            # Last name only
            aliases.append(parts[-1])
            # Initial + last name
            aliases.append(f"{parts[0][0]}. {parts[-1]}")
    elif etype in ("organization", "corporate", "company"):
        # Corporate names: strip suffix for short form, expand suffix for long form
        stripped = _ALIAS_CORP_SUFFIXES.sub("", name).strip()
        stripped = re.sub(r"\s+", " ", stripped)
        if stripped and stripped.lower() != name.lower():
            aliases.append(stripped)

        # Expand suffix if present
        for suffix, expansion in _SUFFIX_EXPANSIONS.items():
            if name.upper().endswith(suffix.upper()):
                expanded = name[: -len(suffix)].strip() + " " + expansion
                aliases.append(expanded)
                break
    elif etype in ("law", "legislation", "term"):
        # Law titles: "Employment Law 2019" -> "Employment Law"
        # Strip trailing year
        no_year = re.sub(r"\s+\d{4}\s*$", "", name).strip()
        if no_year and no_year != name:
            aliases.append(no_year)

    return aliases


def _populate_aliases_from_entity_registry(db: sqlite3.Connection) -> int:
    """Generate and populate aliases from entity_registry into pages.aliases.

    For each doc_id in entity_registry, generate aliases for all entities,
    then UPDATE the aliases column for all pages belonging to that document.

    Returns count of pages updated.
    """
    # Get all entities grouped by doc_id
    rows = db.execute(
        "SELECT doc_id, entity_name, entity_type FROM entity_registry"
    ).fetchall()

    if not rows:
        return 0

    # Group by doc_id
    doc_aliases: dict[str, set[str]] = {}
    for doc_id, entity_name, entity_type in rows:
        if doc_id not in doc_aliases:
            doc_aliases[doc_id] = set()
        for alias in _generate_entity_aliases(entity_name, entity_type):
            doc_aliases[doc_id].add(alias)

    updated = 0
    for doc_id, alias_set in doc_aliases.items():
        if not alias_set:
            continue
        alias_str = " ".join(sorted(alias_set))
        result = db.execute(
            "UPDATE pages SET aliases = ? WHERE doc_id = ?",
            (alias_str, doc_id),
        )
        updated += result.rowcount

    db.commit()
    return updated


# ---------------------------------------------------------------------------
# DB population
# ---------------------------------------------------------------------------

def _populate_pages(db: sqlite3.Connection, compiled_dir: Path, doc_ids: list[str]) -> int:
    """Insert all pages into the pages table.  Returns total page count."""
    total = 0
    for doc_id in doc_ids:
        # Load doc-level metadata for title
        doc_meta = load_compiled_doc_meta(compiled_dir, doc_id)
        title = doc_meta.get("title") or ""

        pages = load_compiled_pages(compiled_dir, doc_id)
        for page in pages:
            entity_names = _extract_entity_names(page)
            concept_tags_json = _extract_concept_tags_json(page)
            has_monetary = _has_concept_tag(page, "payment")
            has_dates = _has_date_entities(page)
            has_definitions = _has_concept_tag(page, "definitions")
            contextual_prefix = page.get("contextual_prefix") or ""
            retrieval_summary = page.get("retrieval_summary") or ""
            aliases = _join_list_field(page, "aliases")
            article_references = _join_list_field(page, "article_references")

            db.execute(
                """INSERT INTO pages (
                    doc_id, page_number, plain_text, markdown, search_text,
                    doc_type, page_role, concept_tags_json,
                    has_monetary_amounts, has_dates, has_definitions,
                    contextual_prefix, retrieval_summary, entity_names,
                    aliases, article_references, title
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    page["doc_id"],
                    page["page_number"],
                    page.get("plain_text", ""),
                    page.get("markdown", ""),
                    page.get("search_text", ""),
                    page.get("doc_type"),
                    page.get("page_role", "body"),
                    concept_tags_json,
                    has_monetary,
                    has_dates,
                    has_definitions,
                    contextual_prefix,
                    retrieval_summary,
                    entity_names,
                    aliases,
                    article_references,
                    title,
                ),
            )
            total += 1
    db.commit()
    return total


def _populate_fts(db: sqlite3.Connection) -> None:
    """Populate FTS5 table from pages table."""
    db.execute(
        """INSERT INTO pages_fts(rowid, search_text, entity_names, aliases,
           retrieval_summary, article_references)
        SELECT rowid, search_text, entity_names, aliases,
               retrieval_summary, article_references
        FROM pages"""
    )
    db.commit()


_LAW_TITLE_RE = re.compile(r"DIFC\s+Law\s+No\.?\s*\d+\s+of\s+\d{4}", re.IGNORECASE)
# Broader: handles "DIFC Courts Law No. (2) of 2025", "Law No. (7) of 2014"
_LAW_NO_BROAD_RE = re.compile(
    r"((?:DIFC\s+)?(?:[\w\s]+?\s+)?Law\s+No\.?\s*\(?\d+\)?\s+of\s+\d{4})", re.IGNORECASE,
)
_FEDERAL_LAW_RE = re.compile(
    r"(Federal\s+Law\s+(?:by\s+Decree\s+)?No\.?\s*\(?\d+\)?\s+of\s+\d{4})", re.IGNORECASE,
)
# "Concerning Dubai International Financial Centre Courts" → extract name
_CONCERNING_RE = re.compile(
    r"Concerning\s+((?:Dubai|DIFC)\s+[A-Za-z\s]+)", re.IGNORECASE,
)

# Extended patterns for regulations, consultation papers, and short law names
_REGULATION_RE = re.compile(r"\b((?:[A-Z][A-Z\s&,'-]+\s+)?(?:REGULATIONS?|RULES))\b")
_CONSULTATION_PAPER_RE = re.compile(
    r"(CONSULTATION\s+PAPER\s+NO\.?\s*\d+(?:\s+of\s+\d{4})?)", re.IGNORECASE,
)
_SHORT_LAW_NAME_RE = re.compile(
    r"([A-Z][A-Z\s&,'-]+\s+LAW)\s*(?:DIFC\s+LAW\s+NO|,\s*\d{4})",
)

_REGULATION_NOISE = {
    "COURT OF FIRST INSTANCE", "COURT OF APPEAL",
    "DUBAI INTERNATIONAL FINANCIAL CENTRE",
    "RULES OF THE DIFC COURTS", "RULES OF THE DIFC",
    "RULES", "REGULATIONS", "AND REGULATIONS",
}


def _clean_regulation_match(match: str) -> str | None:
    """Filter out false positive regulation matches."""
    cleaned = match.strip()
    if len(cleaned) < 10:
        return None
    upper = cleaned.upper()
    if upper in _REGULATION_NOISE:
        return None
    for n in _REGULATION_NOISE:
        if upper.startswith(n):
            return None
    if upper.startswith(("RELATING TO", "PROPOSALS RELATING", "PROPOSED",
                         "OBJECT AND SCOPE", "AMENDMENTS TO THE",
                         "ENACTMENT OF")):
        return None
    if len(cleaned.split()) < 2:
        return None
    return cleaned


def _build_law_title_index(db: sqlite3.Connection) -> int:
    """Build law title index from enricher titles (primary) + regex fallback.

    Step 1: Insert enricher-provided document titles (pages.title) — these
    are structured, accurate, and cover ~200/300 docs.
    Step 2: Regex scan of page 1-2 text for DIFC law numbers, regulations,
    consultation papers, and short law names — catches docs the enricher missed.
    Returns count of rows inserted.
    """
    count = 0
    global_seen: dict[str, set[str]] = {}  # doc_id -> set of normalized patterns

    def _insert(doc_id: str, pattern: str) -> None:
        nonlocal count
        normalized = pattern.lower().strip()
        normalized = re.sub(r"\s+", " ", normalized)
        if not normalized or len(normalized) < 4:
            return
        seen = global_seen.setdefault(doc_id, set())
        if normalized in seen:
            return
        seen.add(normalized)
        db.execute(
            "INSERT INTO law_title_index(pattern, doc_id) VALUES (?, ?)",
            (normalized, doc_id),
        )
        count += 1

    # --- Step 1: Enricher titles (primary source) ---
    title_rows = db.execute(
        "SELECT DISTINCT doc_id, title FROM pages "
        "WHERE title IS NOT NULL AND title != ''"
    ).fetchall()
    for doc_id, title in title_rows:
        # Fix concatenated titles: "LAWDIFC" → "LAW DIFC", "RULESDIFC" → "RULES DIFC"
        fixed = re.sub(r"(LAW|RULES|REGULATIONS)(DIFC)", r"\1 \2", title, flags=re.IGNORECASE)
        _insert(doc_id, fixed)
        # Also insert without "DIFC" prefix for fuzzy matching
        lower = fixed.lower().strip()
        for prefix in ("difc ", "the "):
            if lower.startswith(prefix):
                _insert(doc_id, lower[len(prefix):])

    # --- Step 2: Regex fallback on page 1-2 text ---
    rows = db.execute(
        "SELECT doc_id, page_number, search_text FROM pages "
        "WHERE page_number <= 2 ORDER BY doc_id, page_number"
    ).fetchall()

    # Group text by doc_id (pages 1-2 combined)
    doc_texts: dict[str, str] = {}
    for doc_id, _pn, text in rows:
        doc_texts.setdefault(doc_id, "")
        doc_texts[doc_id] += (text or "") + "\n"

    for doc_id, text in doc_texts.items():
        # 1. DIFC Law No. X of YYYY (strict)
        for match in _LAW_TITLE_RE.findall(text):
            _insert(doc_id, match)
            shorthand = re.sub(r"no\.", "no", match.lower())
            if shorthand != match.lower():
                _insert(doc_id, shorthand)

        # 1b. Broader law number patterns (handles "DIFC Courts Law No. (2)")
        for m in _LAW_NO_BROAD_RE.finditer(text):
            name = re.sub(r"\s+", " ", m.group(1).strip())
            # Strip parentheses from number
            name_clean = re.sub(r"\((\d+)\)", r"\1", name)
            _insert(doc_id, name)
            if name_clean != name:
                _insert(doc_id, name_clean)

        # 1c. Federal laws
        for m in _FEDERAL_LAW_RE.finditer(text):
            name = re.sub(r"\s+", " ", m.group(1).strip())
            name_clean = re.sub(r"\((\d+)\)", r"\1", name)
            _insert(doc_id, name)
            if name_clean != name:
                _insert(doc_id, name_clean)

        # 1d. "Concerning [Name]" clause
        for m in _CONCERNING_RE.finditer(text):
            name = re.sub(r"\s+", " ", m.group(1).strip())
            if len(name) > 10:
                _insert(doc_id, name)

        # 2. Regulation/Rules names
        for m in _REGULATION_RE.finditer(text):
            cleaned = _clean_regulation_match(m.group(1))
            if cleaned:
                _insert(doc_id, cleaned)

        # 3. Consultation papers
        for m in _CONSULTATION_PAPER_RE.finditer(text):
            cp = re.sub(r"\s+", " ", m.group(1).strip())
            _insert(doc_id, cp)

        # 4. Short law names (before DIFC Law No.)
        for m in _SHORT_LAW_NAME_RE.finditer(text):
            name = m.group(1).strip()
            upper = name.upper()
            if len(name) > 5 and upper not in ("DIFC LAW", "PROPOSED LAW", "NEW LAW"):
                if not upper.startswith(("PROPOSED ", "AMENDED ", "NEW ")):
                    _insert(doc_id, name)

    db.commit()
    return count


def _populate_sections(db: sqlite3.Connection, compiled_dir: Path, doc_ids: list[str]) -> int:
    """Insert all sections.  Returns total section count."""
    total = 0
    for doc_id in doc_ids:
        sections = load_compiled_sections(compiled_dir, doc_id)
        for section in sections:
            block_ids = section.get("block_ids", [])
            block_types_json = json.dumps(block_ids, ensure_ascii=False)

            db.execute(
                """INSERT INTO sections (
                    doc_id, section_id, heading_text, section_path,
                    page_numbers_json, markdown, block_types_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc_id,
                    section.get("section_id", ""),
                    section.get("heading_text", ""),
                    section.get("section_path", ""),
                    json.dumps(section.get("page_numbers", []), ensure_ascii=False),
                    section.get("markdown", ""),
                    block_types_json,
                ),
            )
            total += 1
    db.commit()
    return total


def _embed_pages(
    db: sqlite3.Connection,
    isaacus_client: "IsaacusClient",
    embedding_dim: int,
    batch_size: int,
) -> int:
    """Embed all pages and insert into page_vectors.  Returns count.

    Embedding input is enriched: ``doc_type | title | entity_names | concept_tags\\nsearch_text``
    """
    rows = db.execute(
        "SELECT rowid, contextual_prefix, search_text, doc_type, title, "
        "entity_names, concept_tags_json, doc_id, page_number FROM pages"
    ).fetchall()

    if not rows:
        return 0

    total = len(rows)
    num_batches = (total + batch_size - 1) // batch_size

    embedded = 0
    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)
        batch = rows[start:end]

        print(
            f"Embedding pages batch {batch_idx + 1}/{num_batches} "
            f"({len(batch)} pages)...",
            file=sys.stderr,
        )

        texts = []
        for _rowid, prefix, search_text, doc_type, title, entity_names, concept_tags_json, _doc_id, _page_number in batch:
            # Build rich context prefix from enrichment data
            context_parts: list[str] = []
            if doc_type:
                context_parts.append(doc_type)
            if title:
                context_parts.append(title)
            if entity_names:
                context_parts.append(entity_names)
            if concept_tags_json and concept_tags_json != "[]":
                tags = json.loads(concept_tags_json)
                if tags:
                    context_parts.append(" ".join(str(t) for t in tags))

            context_line = " | ".join(context_parts) if context_parts else ""

            if context_line:
                texts.append(f"{context_line}\n{search_text}")
            elif prefix:
                texts.append(f"{prefix} {search_text}")
            else:
                texts.append(search_text)

        embeddings = isaacus_client.embed_documents(texts, dimensions=embedding_dim)

        for i, row in enumerate(batch):
            emb_blob = serialize_float32(embeddings[i])
            db.execute(
                "INSERT INTO page_vectors(page_rowid, embedding) VALUES (?, ?)",
                (row[0], emb_blob),
            )
            # Also insert into page_embeddings (regular table for scoped search)
            db.execute(
                "INSERT INTO page_embeddings(rowid, doc_id, page_number, embedding) VALUES (?, ?, ?, ?)",
                (row[0], row[7], row[8], emb_blob),
            )

        embedded += len(batch)

    db.commit()
    return embedded


def _embed_sections(
    db: sqlite3.Connection,
    isaacus_client: "IsaacusClient",
    embedding_dim: int,
    batch_size: int,
) -> int:
    """Embed all sections and insert into block_vectors.  Returns count.

    Embedding input is enriched with doc-level context: ``doc_type | title\\nheading\\nmarkdown``
    """
    rows = db.execute(
        "SELECT rowid, doc_id, heading_text, markdown FROM sections"
    ).fetchall()

    if not rows:
        return 0

    # Pre-fetch doc-level context (doc_type + title) per doc_id
    doc_context: dict[str, str] = {}
    doc_ids_seen = {r[1] for r in rows}
    for did in doc_ids_seen:
        row = db.execute(
            "SELECT doc_type, title FROM pages WHERE doc_id = ? LIMIT 1", (did,)
        ).fetchone()
        if row:
            parts = [p for p in [row[0], row[1]] if p]
            doc_context[did] = " | ".join(parts) if parts else ""

    total = len(rows)
    num_batches = (total + batch_size - 1) // batch_size

    embedded = 0
    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)
        batch = rows[start:end]

        print(
            f"Embedding sections batch {batch_idx + 1}/{num_batches} "
            f"({len(batch)} sections)...",
            file=sys.stderr,
        )

        texts = []
        for _rowid, doc_id, heading, markdown in batch:
            ctx = doc_context.get(doc_id, "")
            if ctx and heading:
                texts.append(f"{ctx}\n{heading}\n\n{markdown}")
            elif heading:
                texts.append(f"{heading}\n\n{markdown}")
            else:
                texts.append(markdown)

        embeddings = isaacus_client.embed_documents(texts, dimensions=embedding_dim)

        for i, row_data in enumerate(batch):
            emb_blob = serialize_float32(embeddings[i])
            db.execute(
                "INSERT INTO block_vectors(section_rowid, embedding) VALUES (?, ?)",
                (row_data[0], emb_blob),
            )

        embedded += len(batch)

    db.commit()
    return embedded


def _embed_summaries(
    db: sqlite3.Connection,
    isaacus_client: "IsaacusClient",
    embedding_dim: int,
    batch_size: int,
) -> int:
    """Embed non-empty retrieval_summaries into summary_vectors.  Returns count.

    Embedding input is enriched: ``doc_type | title\\nsummary``
    """
    rows = db.execute(
        "SELECT rowid, doc_id, page_number, retrieval_summary, doc_type, title "
        "FROM pages WHERE retrieval_summary != '' AND retrieval_summary IS NOT NULL"
    ).fetchall()

    if not rows:
        return 0

    total = len(rows)
    num_batches = (total + batch_size - 1) // batch_size

    embedded = 0
    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)
        batch = rows[start:end]

        print(
            f"Embedding summaries batch {batch_idx + 1}/{num_batches} "
            f"({len(batch)} summaries)...",
            file=sys.stderr,
        )

        texts = []
        for _rowid, _doc_id, _pn, summary, doc_type, title in batch:
            context_parts = [p for p in [doc_type, title] if p]
            context = " | ".join(context_parts) if context_parts else ""
            if context:
                texts.append(f"{context}\n{summary}")
            else:
                texts.append(summary)

        embeddings = isaacus_client.embed_documents(texts, dimensions=embedding_dim)

        for i, row in enumerate(batch):
            emb_blob = serialize_float32(embeddings[i])
            db.execute(
                "INSERT INTO summary_vectors(page_rowid, embedding) VALUES (?, ?)",
                (row[0], emb_blob),
            )
            db.execute(
                "INSERT INTO summary_embeddings(rowid, doc_id, page_number, embedding) "
                "VALUES (?, ?, ?, ?)",
                (row[0], row[1], row[2], emb_blob),
            )

        embedded += len(batch)

    db.commit()
    return embedded


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _load_external_summaries(db: sqlite3.Connection, summaries_path: Path) -> int:
    """Load pre-generated LLM summaries from a JSON file into pages.retrieval_summary.

    Looks for a ``page_summaries.json`` file next to the DB or at *summaries_path*.
    Returns count of pages updated.
    """
    if not summaries_path.exists():
        return 0

    summaries = json.loads(summaries_path.read_text(encoding="utf-8"))
    updated = 0
    for s in summaries:
        if not s.get("summary") or s.get("error"):
            continue
        result = db.execute(
            "UPDATE pages SET retrieval_summary = ? WHERE doc_id = ? AND page_number = ?",
            (s["summary"], s["doc_id"], s["page_number"]),
        )
        updated += result.rowcount
    db.commit()
    return updated


def build_retrieval_db(
    compiled_dir: Path,
    output_path: Path,
    isaacus_client: "IsaacusClient | None" = None,
    embedding_dim: int = 1792,
    skip_embeddings: bool = False,
    embedding_batch_size: int = 32,
    summaries_path: Path | None = None,
) -> dict:
    """Build the retrieval database.

    1. Create/recreate the SQLite database
    2. Load all compiled page and section data
    3. Load external LLM summaries if available
    4. Populate pages table + FTS5
    5. Populate sections table
    6. If not skip_embeddings: embed pages, sections, and summaries

    Returns summary dict with counts.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove existing DB to ensure clean build
    if output_path.exists():
        output_path.unlink()

    db = sqlite3.connect(str(output_path))
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)

    try:
        # Create core tables
        db.executescript(_SCHEMA_DDL)

        # Create vec tables (always, even if skipping embeddings)
        vec_ddl = _VEC_DDL_TEMPLATE.format(dim=embedding_dim)
        for statement in vec_ddl.strip().split(";"):
            statement = statement.strip()
            if statement:
                db.execute(statement)

        # Create page_embeddings table (regular table for scoped vector search)
        for statement in _PAGE_EMBEDDINGS_DDL.strip().split(";"):
            statement = statement.strip()
            if statement:
                db.execute(statement)

        # Create summary embeddings table
        for statement in _SUMMARY_EMBEDDINGS_DDL.strip().split(";"):
            statement = statement.strip()
            if statement:
                db.execute(statement)

        # Create summary_vectors vec0 table
        db.execute(
            f"""CREATE VIRTUAL TABLE IF NOT EXISTS summary_vectors USING vec0(
                page_rowid INTEGER PRIMARY KEY,
                embedding float[{embedding_dim}]
            )"""
        )

        # Create law title index table
        for statement in _LAW_TITLE_INDEX_DDL.strip().split(";"):
            statement = statement.strip()
            if statement:
                db.execute(statement)

        # Discover documents
        doc_ids = discover_compiled_docs(compiled_dir)
        if not doc_ids:
            return {
                "documents": 0,
                "pages": 0,
                "sections": 0,
                "page_embeddings": 0,
                "section_embeddings": 0,
                "entity_count": 0,
                "article_ref_count": 0,
                "output_path": str(output_path),
            }

        print(f"Found {len(doc_ids)} compiled documents", file=sys.stderr)

        # Populate pages
        page_count = _populate_pages(db, compiled_dir, doc_ids)
        print(f"Inserted {page_count} pages", file=sys.stderr)

        # Populate sections
        section_count = _populate_sections(db, compiled_dir, doc_ids)
        print(f"Inserted {section_count} sections", file=sys.stderr)

        # Entity indexes (Pass 4)
        from .indexes import build_entity_indexes

        idx_summary = build_entity_indexes(db, compiled_dir)
        print(
            f"Built entity indexes: {idx_summary['entities']} entities, "
            f"{idx_summary['articles']} article refs",
            file=sys.stderr,
        )

        # Populate aliases from entity_registry (after entity indexes)
        alias_pages = _populate_aliases_from_entity_registry(db)
        print(f"Populated aliases for {alias_pages} pages", file=sys.stderr)

        # Load external LLM summaries (after pages, before FTS)
        summary_count = 0
        if summaries_path is None:
            # Auto-detect: look for page_summaries.json next to the DB
            auto_path = output_path.parent / "page_summaries.json"
            if auto_path.exists():
                summaries_path = auto_path
        if summaries_path is not None:
            summary_count = _load_external_summaries(db, summaries_path)
            print(f"Loaded {summary_count} external summaries", file=sys.stderr)

        # Populate FTS5 (after aliases and summaries so they are included)
        _populate_fts(db)
        print("Built FTS5 index", file=sys.stderr)

        # Law title index
        law_title_count = _build_law_title_index(db)
        print(f"Built law title index ({law_title_count} entries)", file=sys.stderr)

        # Embeddings
        page_embeddings = 0
        section_embeddings = 0
        if not skip_embeddings:
            if isaacus_client is None:
                raise ValueError(
                    "isaacus_client is required when skip_embeddings=False"
                )
            page_embeddings = _embed_pages(
                db, isaacus_client, embedding_dim, embedding_batch_size
            )
            print(f"Embedded {page_embeddings} pages", file=sys.stderr)

            section_embeddings = _embed_sections(
                db, isaacus_client, embedding_dim, embedding_batch_size
            )
            print(f"Embedded {section_embeddings} sections", file=sys.stderr)

            summary_embeddings_count = _embed_summaries(
                db, isaacus_client, embedding_dim, embedding_batch_size
            )
            print(f"Embedded {summary_embeddings_count} summaries", file=sys.stderr)

        return {
            "documents": len(doc_ids),
            "pages": page_count,
            "sections": section_count,
            "page_embeddings": page_embeddings,
            "section_embeddings": section_embeddings,
            "entity_count": idx_summary["entities"],
            "article_ref_count": idx_summary["articles"],
            "output_path": str(output_path),
        }
    finally:
        db.close()

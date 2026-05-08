"""Tests for retrieval.builder and retrieval.search modules."""

from __future__ import annotations

import json
import random
import sqlite3
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import sqlite_vec

from agentic_legal_rag.retrieval.builder import (
    _extract_concept_tags_json,
    _extract_entity_names,
    _has_concept_tag,
    _has_date_entities,
    _join_list_field,
    _populate_fts,
    _populate_pages,
    _populate_sections,
    build_retrieval_db,
    discover_compiled_docs,
    load_compiled_doc_meta,
    load_compiled_pages,
    load_compiled_sections,
    serialize_float32,
)
from agentic_legal_rag.retrieval.search import (
    HybridSearcher,
    SearchResult,
    rrf_fuse,
    sanitize_fts_query,
)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

def _make_page(doc_id: str, page_number: int, text: str = "", **overrides) -> dict:
    """Create a minimal compiled page dict."""
    base = {
        "doc_id": doc_id,
        "page_number": page_number,
        "plain_text": text or f"Page {page_number} of {doc_id}",
        "search_text": text or f"Page {page_number} of {doc_id}",
        "markdown": f"# Page {page_number}\n\n{text or 'content'}",
        "blocks": [],
        "block_count": 0,
        "page_role": "body",
        "doc_type": None,
        "concept_tags": None,
        "entities": None,
        "contextual_prefix": None,
        "retrieval_summary": None,
        "aliases": None,
        "question_family_tags": None,
        "hypothetical_questions": None,
        "article_references": None,
        "parser": "marker",
        "doc_markdown_path": None,
    }
    base.update(overrides)
    return base


def _make_section(doc_id: str, section_id: str, page_numbers: list[int],
                  heading: str = "", markdown: str = "") -> dict:
    """Create a minimal compiled section dict."""
    return {
        "section_id": section_id,
        "heading_text": heading or f"## {section_id}",
        "doc_id": doc_id,
        "page_numbers": page_numbers,
        "markdown": markdown or f"Section content for {section_id}",
        "block_ids": [f"/page/{page_numbers[0]}/Text/0"],
    }


def _make_document_meta(doc_id: str, page_count: int = 3) -> dict:
    return {
        "doc_id": doc_id,
        "page_count": page_count,
        "block_count": page_count * 5,
        "parse_quality_score": None,
        "doc_type": None,
        "jurisdiction": None,
        "parties": None,
        "judges": None,
        "dates": None,
        "cited_documents": None,
        "defined_terms": None,
    }


def _write_compiled_fixture(tmpdir: str, doc_id: str, pages: list[dict],
                            sections: list[dict], meta: dict | None = None) -> Path:
    """Write a complete compiled directory structure for one document."""
    compiled = Path(tmpdir) / "compiled"
    doc_dir = compiled / doc_id
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # document.json
    m = meta or _make_document_meta(doc_id, page_count=len(pages))
    (doc_dir / "document.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # pages/{n}.json
    for page in pages:
        path = pages_dir / f"{page['page_number']}.json"
        path.write_text(json.dumps(page, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # sections.json
    (doc_dir / "sections.json").write_text(
        json.dumps(sections, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return compiled


def _create_two_doc_fixture(tmpdir: str) -> Path:
    """Create a fixture with 2 docs, 3 pages each."""
    compiled = Path(tmpdir) / "compiled"

    doc1 = "doc_alpha"
    pages1 = [
        _make_page(doc1, 1, "The claimant LXT Real Estate seeks damages for breach of contract"),
        _make_page(doc1, 2, "Article 5 of the DIFC Employment Law governs termination"),
        _make_page(doc1, 3, "The court orders payment of AED 500,000", concept_tags={"payment": 0.95}),
    ]
    sections1 = [
        _make_section(doc1, "/page/0/SectionHeader/0", [1], "## Case Overview", "The claimant LXT seeks damages"),
        _make_section(doc1, "/page/1/SectionHeader/0", [2], "## Legal Basis", "Article 5 governs termination"),
        _make_section(doc1, "/page/2/SectionHeader/0", [3], "## Orders", "Payment of AED 500,000"),
    ]

    doc2 = "doc_beta"
    pages2 = [
        _make_page(doc2, 1, "Employment agreement between Acme Corp and John Smith",
                   entities=[{"name": "Acme Corp", "type": "organization"}, {"name": "John Smith", "type": "person"}]),
        _make_page(doc2, 2, "Probation period commences on 1 January 2025",
                   entities=[{"name": "1 January 2025", "type": "date"}]),
        _make_page(doc2, 3, "The definition of Gross Salary means the total compensation",
                   concept_tags={"definitions": 0.9}),
    ]
    sections2 = [
        _make_section(doc2, "/page/0/SectionHeader/0", [1], "## Parties", "Acme Corp and John Smith"),
        _make_section(doc2, "/page/1/SectionHeader/0", [2], "## Terms", "Probation commences 1 Jan 2025"),
        _make_section(doc2, "/page/2/SectionHeader/0", [2, 3], "## Definitions", "Gross Salary definition"),
    ]

    for doc_id, pages, sections in [(doc1, pages1, sections1), (doc2, pages2, sections2)]:
        _write_compiled_fixture(tmpdir, doc_id, pages, sections)

    return compiled


def _random_embedding(dim: int = 1792) -> list[float]:
    """Generate a random float vector."""
    return [random.uniform(-1.0, 1.0) for _ in range(dim)]


# ---------------------------------------------------------------------------
# Tests: builder helpers
# ---------------------------------------------------------------------------

class TestSerializeFloat32(unittest.TestCase):
    def test_round_trip(self):
        vec = [1.0, 2.0, 3.0, -0.5]
        raw = serialize_float32(vec)
        self.assertEqual(len(raw), 4 * 4)
        unpacked = struct.unpack(f"{len(vec)}f", raw)
        for a, b in zip(vec, unpacked):
            self.assertAlmostEqual(a, b, places=5)


class TestExtractEntityNames(unittest.TestCase):
    def test_with_entities(self):
        page = {"entities": [{"name": "Acme Corp", "type": "org"}, {"name": "John", "type": "person"}]}
        self.assertEqual(_extract_entity_names(page), "Acme Corp John")

    def test_empty_entities(self):
        self.assertEqual(_extract_entity_names({"entities": []}), "")

    def test_none_entities(self):
        self.assertEqual(_extract_entity_names({"entities": None}), "")

    def test_no_entities_key(self):
        self.assertEqual(_extract_entity_names({}), "")

    def test_entity_with_text_field(self):
        page = {"entities": [{"text": "Acme Corp", "type": "org"}]}
        self.assertEqual(_extract_entity_names(page), "Acme Corp")


class TestExtractConceptTagsJson(unittest.TestCase):
    def test_with_tags(self):
        page = {"concept_tags": {"definitions": 0.9, "payment": 0.8}}
        result = json.loads(_extract_concept_tags_json(page))
        self.assertIn("definitions", result)
        self.assertIn("payment", result)

    def test_none_tags(self):
        self.assertEqual(_extract_concept_tags_json({"concept_tags": None}), "[]")


class TestHasConceptTag(unittest.TestCase):
    def test_present(self):
        page = {"concept_tags": {"definitions": 0.9}}
        self.assertEqual(_has_concept_tag(page, "definitions"), 1)

    def test_absent(self):
        page = {"concept_tags": {"definitions": 0.9}}
        self.assertEqual(_has_concept_tag(page, "payment"), 0)

    def test_none(self):
        self.assertEqual(_has_concept_tag({"concept_tags": None}, "definitions"), 0)


class TestHasDateEntities(unittest.TestCase):
    def test_with_date(self):
        page = {"entities": [{"name": "1 Jan 2025", "type": "date"}]}
        self.assertEqual(_has_date_entities(page), 1)

    def test_without_date(self):
        page = {"entities": [{"name": "Acme", "type": "organization"}]}
        self.assertEqual(_has_date_entities(page), 0)

    def test_none(self):
        self.assertEqual(_has_date_entities({"entities": None}), 0)


class TestJoinListField(unittest.TestCase):
    def test_list(self):
        self.assertEqual(_join_list_field({"aliases": ["a", "b"]}, "aliases"), "a b")

    def test_none(self):
        self.assertEqual(_join_list_field({"aliases": None}, "aliases"), "")

    def test_missing(self):
        self.assertEqual(_join_list_field({}, "aliases"), "")


# ---------------------------------------------------------------------------
# Tests: compiled data discovery and loading
# ---------------------------------------------------------------------------

class TestDiscoverCompiledDocs(unittest.TestCase):
    def test_discovers_docs(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            docs = discover_compiled_docs(compiled)
            self.assertEqual(sorted(docs), ["doc_alpha", "doc_beta"])

    def test_empty_dir(self):
        with TemporaryDirectory() as tmpdir:
            compiled = Path(tmpdir) / "compiled"
            compiled.mkdir()
            self.assertEqual(discover_compiled_docs(compiled), [])

    def test_nonexistent_dir(self):
        self.assertEqual(discover_compiled_docs(Path("/nonexistent")), [])


class TestLoadCompiledData(unittest.TestCase):
    def test_load_pages(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            pages = load_compiled_pages(compiled, "doc_alpha")
            self.assertEqual(len(pages), 3)
            self.assertEqual(pages[0]["page_number"], 1)

    def test_load_sections(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            sections = load_compiled_sections(compiled, "doc_alpha")
            self.assertEqual(len(sections), 3)

    def test_load_doc_meta(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            meta = load_compiled_doc_meta(compiled, "doc_alpha")
            self.assertEqual(meta["doc_id"], "doc_alpha")

    def test_load_pages_no_pages_dir(self):
        with TemporaryDirectory() as tmpdir:
            doc_dir = Path(tmpdir) / "compiled" / "empty_doc"
            doc_dir.mkdir(parents=True)
            (doc_dir / "document.json").write_text("{}")
            pages = load_compiled_pages(Path(tmpdir) / "compiled", "empty_doc")
            self.assertEqual(pages, [])


# ---------------------------------------------------------------------------
# Tests: schema creation
# ---------------------------------------------------------------------------

class TestSchemaCreation(unittest.TestCase):
    def test_tables_exist(self):
        """build_retrieval_db creates all expected tables."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            try:
                tables = {
                    row[0]
                    for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
                    ).fetchall()
                }
                for expected in ["pages", "sections", "pages_fts", "page_vectors", "block_vectors"]:
                    self.assertIn(expected, tables, f"Missing table: {expected}")
            finally:
                db.close()

    def test_pages_columns(self):
        """Pages table has the correct columns."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                info = db.execute("PRAGMA table_info(pages)").fetchall()
                col_names = {row[1] for row in info}
                expected_cols = {
                    "doc_id", "page_number", "plain_text", "markdown", "search_text",
                    "doc_type", "page_role", "concept_tags_json",
                    "has_monetary_amounts", "has_dates", "has_definitions",
                    "contextual_prefix", "retrieval_summary", "entity_names",
                    "aliases", "article_references", "title",
                }
                for col in expected_cols:
                    self.assertIn(col, col_names, f"Missing column: {col}")
            finally:
                db.close()


# ---------------------------------------------------------------------------
# Tests: page insertion
# ---------------------------------------------------------------------------

class TestPageInsertion(unittest.TestCase):
    def test_correct_page_count(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            summary = build_retrieval_db(compiled, output, skip_embeddings=True)
            self.assertEqual(summary["pages"], 6)
            self.assertEqual(summary["documents"], 2)

    def test_unique_constraint(self):
        """Same doc_id + page_number cannot be inserted twice."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                count = db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
                self.assertEqual(count, 6)
                # Verify uniqueness
                pairs = db.execute("SELECT doc_id, page_number FROM pages").fetchall()
                self.assertEqual(len(pairs), len(set(pairs)))
            finally:
                db.close()

    def test_enrichment_fields_populated(self):
        """Pages with concept_tags/entities have correct derived fields."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                # doc_alpha page 3 has payment
                row = db.execute(
                    "SELECT has_monetary_amounts FROM pages WHERE doc_id=? AND page_number=?",
                    ("doc_alpha", 3),
                ).fetchone()
                self.assertEqual(row[0], 1)

                # doc_beta page 2 has date entity
                row = db.execute(
                    "SELECT has_dates FROM pages WHERE doc_id=? AND page_number=?",
                    ("doc_beta", 2),
                ).fetchone()
                self.assertEqual(row[0], 1)

                # doc_beta page 3 has definitions
                row = db.execute(
                    "SELECT has_definitions FROM pages WHERE doc_id=? AND page_number=?",
                    ("doc_beta", 3),
                ).fetchone()
                self.assertEqual(row[0], 1)

                # doc_beta page 1 has entity names
                row = db.execute(
                    "SELECT entity_names FROM pages WHERE doc_id=? AND page_number=?",
                    ("doc_beta", 1),
                ).fetchone()
                self.assertIn("Acme Corp", row[0])
                self.assertIn("John Smith", row[0])
            finally:
                db.close()


# ---------------------------------------------------------------------------
# Tests: FTS5
# ---------------------------------------------------------------------------

class TestFTS5Search(unittest.TestCase):
    def test_basic_fts_search(self):
        """FTS5 returns results with BM25 scoring."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                rows = db.execute(
                    """SELECT p.doc_id, p.page_number, bm25(pages_fts, 1.0, 2.0, 1.5, 0.5, 1.5) AS score
                    FROM pages_fts
                    JOIN pages p ON p.rowid = pages_fts.rowid
                    WHERE pages_fts MATCH 'damages'
                    ORDER BY score
                    LIMIT 10""",
                ).fetchall()
                self.assertTrue(len(rows) > 0)
                # Should find doc_alpha page 1 which mentions damages
                doc_ids = [r[0] for r in rows]
                self.assertIn("doc_alpha", doc_ids)
            finally:
                db.close()

    def test_entity_names_column_searchable(self):
        """FTS5 multi-column: searching entity names works."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                # Search for entity name "Acme"
                rows = db.execute(
                    """SELECT p.doc_id, p.page_number
                    FROM pages_fts
                    JOIN pages p ON p.rowid = pages_fts.rowid
                    WHERE pages_fts MATCH 'Acme'
                    LIMIT 10""",
                ).fetchall()
                self.assertTrue(len(rows) > 0)
                # Should find doc_beta page 1 via entity_names column
                found = any(r[0] == "doc_beta" and r[1] == 1 for r in rows)
                self.assertTrue(found, f"Expected doc_beta page 1, got {rows}")
            finally:
                db.close()

    def test_multi_column_weighting(self):
        """Entity names match should rank higher than plain text match for same term."""
        with TemporaryDirectory() as tmpdir:
            # Create a doc where "TestCompany" appears in entity_names on page 1
            # and in search_text on page 2
            compiled_dir = Path(tmpdir) / "compiled"
            doc_id = "doc_weight_test"
            pages = [
                _make_page(doc_id, 1, "Some unrelated legal content",
                           entities=[{"name": "TestCompany", "type": "organization"}]),
                _make_page(doc_id, 2, "TestCompany is mentioned in the body text"),
            ]
            sections = [_make_section(doc_id, "__root__", [1, 2])]
            _write_compiled_fixture(tmpdir, doc_id, pages, sections)

            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled_dir, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                rows = db.execute(
                    """SELECT p.page_number, bm25(pages_fts, 1.0, 2.0, 1.5, 0.5, 1.5) AS score
                    FROM pages_fts
                    JOIN pages p ON p.rowid = pages_fts.rowid
                    WHERE pages_fts MATCH 'TestCompany'
                    ORDER BY score
                    LIMIT 10""",
                ).fetchall()
                # Both pages should be found
                self.assertEqual(len(rows), 2)
                # Page 1 (entity_names match, weight 2.0) should rank higher (more negative BM25)
                page_numbers = [r[0] for r in rows]
                self.assertEqual(page_numbers[0], 1,
                                 f"Expected page 1 first due to entity_names weight, got order {page_numbers}")
            finally:
                db.close()


# ---------------------------------------------------------------------------
# Tests: section insertion
# ---------------------------------------------------------------------------

class TestSectionInsertion(unittest.TestCase):
    def test_correct_section_count(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            summary = build_retrieval_db(compiled, output, skip_embeddings=True)
            self.assertEqual(summary["sections"], 6)

    def test_section_data_integrity(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                rows = db.execute(
                    "SELECT doc_id, section_id, heading_text, page_numbers_json FROM sections WHERE doc_id='doc_alpha'"
                ).fetchall()
                self.assertEqual(len(rows), 3)
                # Check page_numbers_json is valid JSON
                for row in rows:
                    pn = json.loads(row[3])
                    self.assertIsInstance(pn, list)
            finally:
                db.close()


# ---------------------------------------------------------------------------
# Tests: sqlite-vec table creation and vector insertion
# ---------------------------------------------------------------------------

class TestVecTables(unittest.TestCase):
    def test_vec_tables_exist_even_with_skip(self):
        """Vec tables are created even when skipping embeddings."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            try:
                # Should not raise
                db.execute("SELECT COUNT(*) FROM page_vectors").fetchone()
                db.execute("SELECT COUNT(*) FROM block_vectors").fetchone()
            finally:
                db.close()

    def test_manual_vector_insert_and_search(self):
        """Can insert and search vectors in the vec tables."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            try:
                dim = 1792
                # Insert mock embeddings for first 3 pages
                pages = db.execute("SELECT rowid FROM pages LIMIT 3").fetchall()
                embeddings = []
                for i, (rowid,) in enumerate(pages):
                    emb = [0.0] * dim
                    emb[i] = 1.0  # orthogonal vectors
                    embeddings.append(emb)
                    db.execute(
                        "INSERT INTO page_vectors(page_rowid, embedding) VALUES (?, ?)",
                        (rowid, serialize_float32(emb)),
                    )
                db.commit()

                # Search: query close to first vector
                query = [0.0] * dim
                query[0] = 1.0
                query_bytes = serialize_float32(query)

                results = db.execute(
                    """SELECT pv.page_rowid, pv.distance
                    FROM page_vectors pv
                    WHERE pv.embedding MATCH ?
                        AND k = 3
                    ORDER BY pv.distance""",
                    (query_bytes,),
                ).fetchall()

                self.assertEqual(len(results), 3)
                # First result should be closest (page with emb[0]=1.0)
                self.assertEqual(results[0][0], pages[0][0])
            finally:
                db.close()


# ---------------------------------------------------------------------------
# Tests: RRF fusion
# ---------------------------------------------------------------------------

class TestRRFFusion(unittest.TestCase):
    def test_basic_fusion(self):
        list1 = [("doc1", 1, 10.0), ("doc1", 2, 8.0), ("doc2", 1, 5.0)]
        list2 = [("doc2", 1, 9.0), ("doc1", 1, 7.0), ("doc1", 3, 3.0)]

        results = rrf_fuse([list1, list2], k=60)
        self.assertTrue(len(results) > 0)

        # doc1/1 appears in both lists, should have highest score
        top = results[0]
        self.assertEqual(top.doc_id, "doc1")
        self.assertEqual(top.page_number, 1)
        self.assertIn("list_0", top.sources)
        self.assertIn("list_1", top.sources)

    def test_fusion_score_calculation(self):
        """Verify exact RRF score for a known case."""
        list1 = [("doc1", 1, 10.0)]
        list2 = [("doc1", 1, 10.0)]
        k = 60

        results = rrf_fuse([list1, list2], k=k)
        expected_score = 1.0 / (k + 1) + 1.0 / (k + 1)
        self.assertAlmostEqual(results[0].rrf_score, expected_score, places=10)

    def test_fusion_with_weights(self):
        """Weighted RRF: higher weight list contributes more."""
        list1 = [("doc1", 1, 10.0)]
        list2 = [("doc1", 2, 10.0)]
        k = 60

        results = rrf_fuse([list1, list2], k=k, weights=[2.0, 1.0])
        # doc1/1 (weight 2.0) should score higher than doc1/2 (weight 1.0)
        self.assertEqual(results[0].doc_id, "doc1")
        self.assertEqual(results[0].page_number, 1)

    def test_fusion_ordering(self):
        """Items appearing in more lists rank higher."""
        list1 = [("doc1", 1, 0.0), ("doc1", 2, 0.0)]
        list2 = [("doc1", 1, 0.0), ("doc1", 3, 0.0)]
        list3 = [("doc1", 1, 0.0), ("doc1", 4, 0.0)]

        results = rrf_fuse([list1, list2, list3], k=60)
        # doc1/1 in all 3 lists; others in only 1
        self.assertEqual(results[0].doc_id, "doc1")
        self.assertEqual(results[0].page_number, 1)

    def test_empty_lists(self):
        results = rrf_fuse([[], []])
        self.assertEqual(results, [])

    def test_source_labels(self):
        list1 = [("doc1", 1, 0.0)]
        list2 = [("doc1", 2, 0.0)]
        list3 = [("doc1", 3, 0.0)]

        results = rrf_fuse([list1, list2, list3], source_labels=["fts", "vec", "sec"])
        sources_map = {(r.doc_id, r.page_number): r.sources for r in results}
        self.assertEqual(sources_map[("doc1", 1)], ["fts"])
        self.assertEqual(sources_map[("doc1", 2)], ["vec"])
        self.assertEqual(sources_map[("doc1", 3)], ["sec"])


# ---------------------------------------------------------------------------
# Tests: sanitize_fts_query
# ---------------------------------------------------------------------------

class TestSanitizeFtsQuery(unittest.TestCase):
    def test_clean_query(self):
        result = sanitize_fts_query("hello world")
        self.assertIn("hello", result)
        self.assertIn("world", result)
        self.assertIn("OR", result)

    def test_strips_special_chars(self):
        result = sanitize_fts_query("test: {foo} (bar)")
        self.assertIn("test", result)
        self.assertIn("foo", result)
        self.assertIn("bar", result)

    def test_empty_result(self):
        self.assertEqual(sanitize_fts_query("!!!"), "")

    def test_preserves_article_number(self):
        result = sanitize_fts_query("Article 5")
        self.assertIn('"Article 5"', result)

    def test_article_citation_as_phrase(self):
        result = sanitize_fts_query("Article 8(1)")
        self.assertIn('"Article 8 1"', result)

    def test_section_citation(self):
        result = sanitize_fts_query("s.25(1)")
        self.assertIn('"s 25 1"', result)

    def test_rdc_citation(self):
        result = sanitize_fts_query("RDC 44.11(1)")
        self.assertIn('"RDC 44 11 1"', result)

    def test_nested_subsections(self):
        result = sanitize_fts_query("Article 20(2)(a)(iii)")
        self.assertIn('"Article 20 2 a iii"', result)

    def test_citation_in_sentence(self):
        result = sanitize_fts_query("What does Article 8(1) say about termination?")
        self.assertIn('"Article 8 1"', result)
        self.assertIn("termination", result)

    def test_part_citation(self):
        result = sanitize_fts_query("Part 50 of the rules")
        self.assertIn('"Part 50"', result)

    def test_clause_citation(self):
        result = sanitize_fts_query("Clause 4(a)")
        self.assertIn('"Clause 4 a"', result)

    def test_uses_or_between_tokens(self):
        """Tokens are OR'd so long queries don't require every word to match."""
        result = sanitize_fts_query("permitted operate branch DIFC")
        self.assertEqual(result, "permitted OR operate OR branch OR DIFC")


# ---------------------------------------------------------------------------
# Tests: HybridSearcher (FTS-only path, skip vector search)
# ---------------------------------------------------------------------------

class TestHybridSearcherFTS(unittest.TestCase):
    """Test HybridSearcher FTS and page text methods (no embeddings needed)."""

    def test_fts_search(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            # We can't create a full HybridSearcher without an IsaacusClient,
            # but we can test the DB directly
            db = sqlite3.connect(str(output))
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            try:
                cleaned = sanitize_fts_query("damages breach contract")
                rows = db.execute(
                    """SELECT p.rowid, p.doc_id, p.page_number,
                       bm25(pages_fts, 1.0, 2.0, 1.5, 0.5, 1.5) AS score
                    FROM pages_fts
                    JOIN pages p ON p.rowid = pages_fts.rowid
                    WHERE pages_fts MATCH ?
                    ORDER BY score
                    LIMIT 10""",
                    (cleaned,),
                ).fetchall()
                self.assertTrue(len(rows) > 0)
            finally:
                db.close()

    def test_get_page_text(self):
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"
            build_retrieval_db(compiled, output, skip_embeddings=True)

            db = sqlite3.connect(str(output))
            try:
                row = db.execute(
                    "SELECT plain_text, markdown FROM pages WHERE doc_id=? AND page_number=?",
                    ("doc_alpha", 1),
                ).fetchone()
                self.assertIn("claimant", row[0])
                self.assertIn("Page 1", row[1])
            finally:
                db.close()


# ---------------------------------------------------------------------------
# Tests: build_retrieval_db integration
# ---------------------------------------------------------------------------

class TestBuildRetrievalDbIntegration(unittest.TestCase):
    def test_full_build_skip_embeddings(self):
        """Integration: full build with skip_embeddings=True."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"

            summary = build_retrieval_db(compiled, output, skip_embeddings=True)

            self.assertEqual(summary["documents"], 2)
            self.assertEqual(summary["pages"], 6)
            self.assertEqual(summary["sections"], 6)
            self.assertEqual(summary["page_embeddings"], 0)
            self.assertEqual(summary["section_embeddings"], 0)
            self.assertIn("output_path", summary)

    def test_build_empty_compiled(self):
        """Build with no compiled documents."""
        with TemporaryDirectory() as tmpdir:
            compiled = Path(tmpdir) / "compiled"
            compiled.mkdir()
            output = Path(tmpdir) / "retrieval.sqlite3"

            summary = build_retrieval_db(compiled, output, skip_embeddings=True)
            self.assertEqual(summary["documents"], 0)
            self.assertEqual(summary["pages"], 0)

    def test_build_recreates_db(self):
        """Building twice recreates the database (no duplicates)."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"

            build_retrieval_db(compiled, output, skip_embeddings=True)
            summary = build_retrieval_db(compiled, output, skip_embeddings=True)

            self.assertEqual(summary["pages"], 6)

    def test_build_without_enrichment(self):
        """Build works when all enrichment fields are None (Pass 2 not run)."""
        with TemporaryDirectory() as tmpdir:
            compiled_dir = Path(tmpdir) / "compiled"
            doc_id = "doc_no_enrichment"
            pages = [
                _make_page(doc_id, 1, "Simple page with no enrichment"),
                _make_page(doc_id, 2, "Another page"),
            ]
            sections = [_make_section(doc_id, "__root__", [1, 2])]
            _write_compiled_fixture(tmpdir, doc_id, pages, sections)

            output = Path(tmpdir) / "retrieval.sqlite3"
            summary = build_retrieval_db(compiled_dir, output, skip_embeddings=True)

            self.assertEqual(summary["pages"], 2)

            db = sqlite3.connect(str(output))
            try:
                row = db.execute(
                    "SELECT entity_names, concept_tags_json, has_monetary_amounts FROM pages WHERE page_number=1"
                ).fetchone()
                self.assertEqual(row[0], "")
                self.assertEqual(row[1], "[]")
                self.assertEqual(row[2], 0)
            finally:
                db.close()

    def test_build_raises_without_client(self):
        """skip_embeddings=False without client raises ValueError."""
        with TemporaryDirectory() as tmpdir:
            compiled = _create_two_doc_fixture(tmpdir)
            output = Path(tmpdir) / "retrieval.sqlite3"

            with self.assertRaises(ValueError):
                build_retrieval_db(compiled, output, skip_embeddings=False, isaacus_client=None)


if __name__ == "__main__":
    unittest.main()

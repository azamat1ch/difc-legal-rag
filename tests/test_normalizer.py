from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agentic_legal_rag.ingestion.normalizer import (
    build_block,
    build_enriched_page_record,
    classify_page_role,
    extract_blocks,
    group_blocks_by_page,
    group_blocks_into_sections,
    normalize_document,
    write_compiled_document,
)
from agentic_legal_rag.models import Block, DocumentMeta, Section


SAMPLE_SECTION_HEADER_BLOCK = {
    "id": "/page/0/SectionHeader/0",
    "block_type": "SectionHeader",
    "html": "<h1><b>Case Title</b></h1>",
    "page": 0,
    "polygon": [[62, 386], [1531, 386], [1531, 437], [62, 437]],
    "bbox": [62.0, 386.0, 1531.0, 437.0],
    "section_hierarchy": {"1": "/page/0/SectionHeader/0"},
    "images": {},
    "markdown": "# **Case Title**",
    "inference_failed": False,
}

SAMPLE_TEXT_BLOCK = {
    "id": "/page/0/Text/0",
    "block_type": "Text",
    "html": "<p>The claimant seeks damages.</p>",
    "page": 0,
    "polygon": [[62, 440], [1531, 440], [1531, 500], [62, 500]],
    "bbox": [62.0, 440.0, 1531.0, 500.0],
    "section_hierarchy": {"1": "/page/0/SectionHeader/0"},
    "images": {},
    "markdown": "The claimant seeks damages.",
    "inference_failed": False,
}

SAMPLE_TEXT_BLOCK_PAGE2 = {
    "id": "/page/1/Text/0",
    "block_type": "Text",
    "html": "<p>Further details follow.</p>",
    "page": 1,
    "polygon": [[62, 100], [1531, 100], [1531, 160], [62, 160]],
    "bbox": [62.0, 100.0, 1531.0, 160.0],
    "section_hierarchy": {"1": "/page/0/SectionHeader/0"},
    "images": {},
    "markdown": "Further details follow.",
    "inference_failed": False,
}

SAMPLE_ORPHAN_TEXT_BLOCK = {
    "id": "/page/0/Text/1",
    "block_type": "Text",
    "html": "<p>Orphan paragraph.</p>",
    "page": 0,
    "polygon": [[62, 510], [1531, 510], [1531, 560], [62, 560]],
    "bbox": [62.0, 510.0, 1531.0, 560.0],
    "section_hierarchy": {},
    "images": {},
    "markdown": "Orphan paragraph.",
    "inference_failed": False,
}

SAMPLE_TABLE_BLOCK = {
    "id": "/page/0/Table/0",
    "block_type": "Table",
    "html": "<table><tr><td>A</td><td>B</td></tr></table>",
    "page": 0,
    "bbox": [62.0, 600.0, 1531.0, 700.0],
    "section_hierarchy": {},
    "markdown": "| A | B |\n|---|---|\n| 1 | 2 |",
    "inference_failed": False,
}

SAMPLE_PAGE_HEADER_BLOCK = {
    "id": "/page/0/PageHeader/0",
    "block_type": "PageHeader",
    "html": "<p>Page 1</p>",
    "page": 0,
    "bbox": [62.0, 10.0, 1531.0, 40.0],
    "section_hierarchy": {},
    "markdown": "Page 1",
    "inference_failed": False,
}

SAMPLE_LIST_GROUP_BLOCK = {
    "id": "/page/0/ListGroup/0",
    "block_type": "ListGroup",
    "html": "<ul><li>Item 1</li><li>Item 2</li></ul>",
    "page": 0,
    "bbox": [62.0, 300.0, 1531.0, 400.0],
    "section_hierarchy": {},
    "markdown": "- Item 1\n- Item 2",
    "inference_failed": False,
}


def _make_minimal_artifact(blocks: list[dict] | None = None, page_count: int = 1) -> dict:
    if blocks is None:
        blocks = [SAMPLE_SECTION_HEADER_BLOCK, SAMPLE_TEXT_BLOCK]
    return {
        "output_format": "markdown,chunks",
        "status": "complete",
        "page_count": page_count,
        "parse_quality_score": 0.95,
        "chunks": {"blocks": blocks},
        "markdown": "",
    }


class BuildBlockTest(unittest.TestCase):
    def test_basic_section_header(self) -> None:
        block = build_block(SAMPLE_SECTION_HEADER_BLOCK)
        self.assertEqual(block.block_id, "/page/0/SectionHeader/0")
        self.assertEqual(block.block_type, "SectionHeader")
        self.assertEqual(block.page, 0)
        self.assertEqual(block.page_number, 1)
        self.assertEqual(block.markdown, "# **Case Title**")
        self.assertEqual(block.html, "<h1><b>Case Title</b></h1>")
        self.assertEqual(block.bbox, [62.0, 386.0, 1531.0, 437.0])
        self.assertEqual(block.section_hierarchy, {"1": "/page/0/SectionHeader/0"})
        self.assertFalse(block.inference_failed)

    def test_basic_text_block(self) -> None:
        block = build_block(SAMPLE_TEXT_BLOCK)
        self.assertEqual(block.block_id, "/page/0/Text/0")
        self.assertEqual(block.block_type, "Text")
        self.assertEqual(block.page_number, 1)
        self.assertEqual(block.markdown, "The claimant seeks damages.")

    def test_missing_bbox_returns_none(self) -> None:
        raw = {**SAMPLE_TEXT_BLOCK, "bbox": None}
        block = build_block(raw)
        self.assertIsNone(block.bbox)

    def test_malformed_bbox_returns_none(self) -> None:
        raw = {**SAMPLE_TEXT_BLOCK, "bbox": [1.0, 2.0]}
        block = build_block(raw)
        self.assertIsNone(block.bbox)

    def test_missing_section_hierarchy_defaults_empty(self) -> None:
        raw = dict(SAMPLE_TEXT_BLOCK)
        del raw["section_hierarchy"]
        block = build_block(raw)
        self.assertEqual(block.section_hierarchy, {})

    def test_inference_failed_true(self) -> None:
        raw = {**SAMPLE_TEXT_BLOCK, "inference_failed": True}
        block = build_block(raw)
        self.assertTrue(block.inference_failed)


class ExtractBlocksTest(unittest.TestCase):
    def test_extracts_all_blocks(self) -> None:
        artifact = _make_minimal_artifact([SAMPLE_SECTION_HEADER_BLOCK, SAMPLE_TEXT_BLOCK])
        blocks = extract_blocks(artifact)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].block_type, "SectionHeader")
        self.assertEqual(blocks[1].block_type, "Text")

    def test_empty_artifact(self) -> None:
        blocks = extract_blocks({"chunks": {"blocks": []}})
        self.assertEqual(blocks, [])

    def test_missing_chunks_key(self) -> None:
        blocks = extract_blocks({})
        self.assertEqual(blocks, [])

    def test_chunks_not_dict(self) -> None:
        blocks = extract_blocks({"chunks": "invalid"})
        self.assertEqual(blocks, [])


class GroupBlocksByPageTest(unittest.TestCase):
    def test_single_page(self) -> None:
        blocks = [build_block(SAMPLE_SECTION_HEADER_BLOCK), build_block(SAMPLE_TEXT_BLOCK)]
        grouped = group_blocks_by_page(blocks)
        self.assertIn(1, grouped)
        self.assertEqual(len(grouped[1]), 2)

    def test_multiple_pages(self) -> None:
        blocks = [
            build_block(SAMPLE_SECTION_HEADER_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK_PAGE2),
        ]
        grouped = group_blocks_by_page(blocks)
        self.assertIn(1, grouped)
        self.assertIn(2, grouped)
        self.assertEqual(len(grouped[1]), 2)
        self.assertEqual(len(grouped[2]), 1)

    def test_empty_blocks(self) -> None:
        grouped = group_blocks_by_page([])
        self.assertEqual(grouped, {})


class GroupBlocksIntoSectionsTest(unittest.TestCase):
    def test_root_section_for_orphan_blocks(self) -> None:
        blocks = [build_block(SAMPLE_ORPHAN_TEXT_BLOCK)]
        sections = group_blocks_into_sections(blocks, "test-doc")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].section_id, "__root__")
        self.assertEqual(sections[0].heading_text, "")
        self.assertEqual(len(sections[0].blocks), 1)

    def test_named_section(self) -> None:
        blocks = [
            build_block(SAMPLE_SECTION_HEADER_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK),
        ]
        sections = group_blocks_into_sections(blocks, "test-doc")
        # Both blocks have section_hierarchy pointing to SectionHeader/0
        named_sections = [s for s in sections if s.section_id != "__root__"]
        self.assertEqual(len(named_sections), 1)
        self.assertEqual(named_sections[0].section_id, "/page/0/SectionHeader/0")
        self.assertEqual(named_sections[0].heading_text, "# **Case Title**")

    def test_multi_page_section(self) -> None:
        blocks = [
            build_block(SAMPLE_SECTION_HEADER_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK_PAGE2),
        ]
        sections = group_blocks_into_sections(blocks, "test-doc")
        named_sections = [s for s in sections if s.section_id != "__root__"]
        self.assertEqual(len(named_sections), 1)
        section = named_sections[0]
        self.assertEqual(section.page_numbers, (1, 2))
        self.assertEqual(len(section.blocks), 3)

    def test_mixed_named_and_root_sections(self) -> None:
        blocks = [
            build_block(SAMPLE_SECTION_HEADER_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK),
            build_block(SAMPLE_ORPHAN_TEXT_BLOCK),
        ]
        sections = group_blocks_into_sections(blocks, "test-doc")
        section_ids = {s.section_id for s in sections}
        self.assertIn("__root__", section_ids)
        self.assertIn("/page/0/SectionHeader/0", section_ids)

    def test_section_header_no_children_no_hierarchy(self) -> None:
        """A SectionHeader with no hierarchy and not referenced as parent forms its own section."""
        lonely_header = {
            "id": "/page/0/SectionHeader/1",
            "block_type": "SectionHeader",
            "html": "<h2>Appendix</h2>",
            "page": 0,
            "bbox": [62.0, 700.0, 1531.0, 730.0],
            "section_hierarchy": {},
            "markdown": "## Appendix",
            "inference_failed": False,
        }
        blocks = [build_block(lonely_header)]
        sections = group_blocks_into_sections(blocks, "test-doc")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].section_id, "/page/0/SectionHeader/1")
        self.assertEqual(sections[0].heading_text, "## Appendix")


class ClassifyPageRoleTest(unittest.TestCase):
    def test_empty_blocks_returns_body(self) -> None:
        self.assertEqual(classify_page_role([]), "body")

    def test_all_page_header_returns_header(self) -> None:
        blocks = [build_block(SAMPLE_PAGE_HEADER_BLOCK)]
        self.assertEqual(classify_page_role(blocks), "header")

    def test_majority_table_returns_table(self) -> None:
        blocks = [
            build_block(SAMPLE_TABLE_BLOCK),
            build_block(SAMPLE_TABLE_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK),
        ]
        self.assertEqual(classify_page_role(blocks), "table")

    def test_signature_patterns(self) -> None:
        sig_block_1 = {
            **SAMPLE_TEXT_BLOCK,
            "id": "/page/0/Text/10",
            "markdown": "Signed by the arbitrator on this day.",
        }
        sig_block_2 = {
            **SAMPLE_TEXT_BLOCK,
            "id": "/page/0/Text/11",
            "markdown": "Signature of the respondent's counsel.",
        }
        blocks = [build_block(sig_block_1), build_block(sig_block_2)]
        self.assertEqual(classify_page_role(blocks), "signature")

    def test_majority_list_group_returns_annex(self) -> None:
        blocks = [
            build_block(SAMPLE_LIST_GROUP_BLOCK),
            build_block(SAMPLE_LIST_GROUP_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK),
        ]
        self.assertEqual(classify_page_role(blocks), "annex")

    def test_mixed_blocks_returns_body(self) -> None:
        blocks = [
            build_block(SAMPLE_SECTION_HEADER_BLOCK),
            build_block(SAMPLE_TEXT_BLOCK),
        ]
        self.assertEqual(classify_page_role(blocks), "body")


class BuildEnrichedPageRecordTest(unittest.TestCase):
    def test_all_fields_populated(self) -> None:
        blocks = [build_block(SAMPLE_SECTION_HEADER_BLOCK), build_block(SAMPLE_TEXT_BLOCK)]
        record = build_enriched_page_record(
            doc_id="test-doc",
            page_number=1,
            blocks=blocks,
            doc_markdown_path="/path/to/doc.md",
        )
        self.assertEqual(record.doc_id, "test-doc")
        self.assertEqual(record.page_number, 1)
        self.assertIn("Case Title", record.plain_text)
        self.assertIn("claimant", record.plain_text)
        self.assertTrue(len(record.search_text) > 0)
        self.assertIn("Case Title", record.markdown)
        self.assertEqual(len(record.blocks), 2)
        self.assertEqual(record.block_count, 2)
        self.assertEqual(record.page_role, "body")
        self.assertEqual(record.parser, "marker")
        self.assertEqual(record.doc_markdown_path, "/path/to/doc.md")

        # Pass 2 fields should be None
        self.assertIsNone(record.doc_type)
        self.assertIsNone(record.concept_tags)
        self.assertIsNone(record.entities)

        # Pass 3 fields should be None
        self.assertIsNone(record.contextual_prefix)
        self.assertIsNone(record.retrieval_summary)
        self.assertIsNone(record.aliases)
        self.assertIsNone(record.question_family_tags)
        self.assertIsNone(record.hypothetical_questions)
        self.assertIsNone(record.article_references)

    def test_blocks_are_serialized_dicts(self) -> None:
        blocks = [build_block(SAMPLE_TEXT_BLOCK)]
        record = build_enriched_page_record("doc", 1, blocks)
        self.assertIsInstance(record.blocks[0], dict)
        self.assertEqual(record.blocks[0]["block_id"], "/page/0/Text/0")


class WriteCompiledDocumentTest(unittest.TestCase):
    def test_file_structure_and_roundtrip(self) -> None:
        with TemporaryDirectory() as tmpdir:
            compiled_dir = Path(tmpdir)
            doc_id = "test-doc"

            blocks = [build_block(SAMPLE_SECTION_HEADER_BLOCK), build_block(SAMPLE_TEXT_BLOCK)]
            sections = group_blocks_into_sections(blocks, doc_id)
            page_records = [
                build_enriched_page_record(doc_id, 1, blocks),
            ]
            meta = DocumentMeta(
                doc_id=doc_id,
                page_count=1,
                block_count=2,
                parse_quality_score=0.95,
            )

            write_compiled_document(compiled_dir, doc_id, meta, page_records, blocks, sections)

            doc_dir = compiled_dir / doc_id

            # Verify document.json
            self.assertTrue((doc_dir / "document.json").exists())
            doc_meta = json.loads((doc_dir / "document.json").read_text(encoding="utf-8"))
            self.assertEqual(doc_meta["doc_id"], doc_id)
            self.assertEqual(doc_meta["page_count"], 1)
            self.assertEqual(doc_meta["block_count"], 2)
            self.assertAlmostEqual(doc_meta["parse_quality_score"], 0.95)

            # Verify blocks.jsonl
            self.assertTrue((doc_dir / "blocks.jsonl").exists())
            block_lines = (doc_dir / "blocks.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(block_lines), 2)
            first_block = json.loads(block_lines[0])
            self.assertEqual(first_block["block_id"], "/page/0/SectionHeader/0")

            # Verify sections.json
            self.assertTrue((doc_dir / "sections.json").exists())
            sections_data = json.loads((doc_dir / "sections.json").read_text(encoding="utf-8"))
            self.assertIsInstance(sections_data, list)
            self.assertTrue(len(sections_data) >= 1)

            # Verify pages/1.json
            self.assertTrue((doc_dir / "pages" / "1.json").exists())
            page_data = json.loads((doc_dir / "pages" / "1.json").read_text(encoding="utf-8"))
            self.assertEqual(page_data["doc_id"], doc_id)
            self.assertEqual(page_data["page_number"], 1)
            self.assertIn("Case Title", page_data["plain_text"])


class NormalizeDocumentTest(unittest.TestCase):
    def test_integration_minimal_artifact(self) -> None:
        with TemporaryDirectory() as tmpdir:
            compiled_dir = Path(tmpdir) / "compiled"
            artifact = _make_minimal_artifact(
                [SAMPLE_SECTION_HEADER_BLOCK, SAMPLE_TEXT_BLOCK, SAMPLE_TEXT_BLOCK_PAGE2],
                page_count=2,
            )
            meta = normalize_document(
                doc_id="test-doc",
                artifact=artifact,
                compiled_dir=compiled_dir,
            )

            self.assertEqual(meta.doc_id, "test-doc")
            self.assertEqual(meta.page_count, 2)
            self.assertEqual(meta.block_count, 3)
            self.assertAlmostEqual(meta.parse_quality_score, 0.95)

            doc_dir = compiled_dir / "test-doc"
            self.assertTrue(doc_dir.exists())
            self.assertTrue((doc_dir / "document.json").exists())
            self.assertTrue((doc_dir / "blocks.jsonl").exists())
            self.assertTrue((doc_dir / "sections.json").exists())
            self.assertTrue((doc_dir / "pages" / "1.json").exists())
            self.assertTrue((doc_dir / "pages" / "2.json").exists())

            # Verify page 1 content
            page1 = json.loads((doc_dir / "pages" / "1.json").read_text(encoding="utf-8"))
            self.assertEqual(page1["page_number"], 1)
            self.assertEqual(page1["block_count"], 2)

            # Verify page 2 content
            page2 = json.loads((doc_dir / "pages" / "2.json").read_text(encoding="utf-8"))
            self.assertEqual(page2["page_number"], 2)
            self.assertEqual(page2["block_count"], 1)


if __name__ == "__main__":
    unittest.main()

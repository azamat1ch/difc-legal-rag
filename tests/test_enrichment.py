"""Tests for the enrichment package (Pass 2).

All Isaacus API calls are mocked — no real network traffic.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from agentic_legal_rag.enrichment.client import IsaacusClient
from agentic_legal_rag.enrichment.classifier import (
    CONCEPT_QUERIES,
    classify_all_documents,
    classify_document,
)
from agentic_legal_rag.enrichment.enricher import (
    enrich_all_documents,
    load_document_text,
    parse_ilgs_to_entities,
    parse_ilgs_to_metadata,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

SAMPLE_TEXT = "This Agreement is entered into by Alpha Corp and Beta LLC on 1 January 2024."

SAMPLE_ILGS_DOC: dict = {
    "text": SAMPLE_TEXT,
    "type": "contract",
    "jurisdiction": "GB",
    "version": "ilgs@1",
    "title": {"start": 0, "end": 14},
    "subtitle": None,
    "segments": [
        {
            "id": "seg:1",
            "kind": "unit",
            "type": "clause",
            "category": "main",
            "type_name": None,
            "code": None,
            "title": None,
            "parent": None,
            "children": [],
            "level": 0,
            "span": {"start": 0, "end": len(SAMPLE_TEXT)},
        }
    ],
    "crossreferences": [],
    "persons": [
        {
            "id": "per:1",
            "name": {"start": 42, "end": 52},
            "type": "corporate",
            "role": "buyer",
            "parent": None,
            "children": [],
            "residence": None,
            "mentions": [{"start": 42, "end": 52}],
        },
        {
            "id": "per:2",
            "name": {"start": 57, "end": 65},
            "type": "corporate",
            "role": "seller",
            "parent": None,
            "children": [],
            "residence": None,
            "mentions": [{"start": 57, "end": 65}],
        },
    ],
    "locations": [
        {
            "id": "loc:1",
            "name": {"start": 42, "end": 52},
            "type": "country",
            "parent": None,
            "children": [],
            "mentions": [{"start": 42, "end": 52}],
        }
    ],
    "emails": [],
    "websites": [],
    "phone_numbers": [],
    "id_numbers": [],
    "terms": [
        {
            "id": "term:1",
            "name": {"start": 5, "end": 14},
            "meaning": {"start": 0, "end": len(SAMPLE_TEXT)},
            "mentions": [],
        }
    ],
    "external_documents": [
        {
            "id": "exd:1",
            "name": {"start": 0, "end": 14},
            "type": "contract",
            "jurisdiction": "GB",
            "reception": "neutral",
            "mentions": [{"start": 0, "end": 14}],
            "pinpoints": [],
        }
    ],
    "dates": [
        {
            "value": "2024-01-01",
            "type": "signature",
            "person": None,
            "mentions": [{"start": 69, "end": 84}],
        }
    ],
    "quotes": [],
    "headings": [],
    "junk": [],
}


def _make_compiled_dir(tmp: Path, doc_id: str = "doc-001") -> Path:
    """Create a minimal compiled/{doc_id}/ directory for testing."""
    compiled = tmp / "compiled"
    doc_dir = compiled / doc_id
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True)

    doc_meta = {
        "doc_id": doc_id,
        "page_count": 2,
        "block_count": 4,
        "parse_quality_score": 0.95,
    }
    (doc_dir / "document.json").write_text(
        json.dumps(doc_meta, indent=2) + "\n", encoding="utf-8"
    )

    for page_num in [1, 2]:
        page_data = {
            "doc_id": doc_id,
            "page_number": page_num,
            "plain_text": f"Page {page_num} text content.",
            "search_text": f"page {page_num} text content",
            "markdown": f"# Page {page_num}\n\nSome content on page {page_num}.",
            "blocks": [],
            "block_count": 2,
            "page_role": "body",
            "parser": "marker",
        }
        (pages_dir / f"{page_num}.json").write_text(
            json.dumps(page_data, indent=2) + "\n", encoding="utf-8"
        )

    return compiled


# ------------------------------------------------------------------
# IsaacusClient tests
# ------------------------------------------------------------------

class TestIsaacusClientInit(unittest.TestCase):
    """Test client initialisation and env-var handling."""

    def test_raises_without_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("ISAACUS_API_KEY", None)
            with self.assertRaises(ValueError):
                IsaacusClient()

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_uses_env_var(self, mock_cls):
        with patch.dict(os.environ, {"ISAACUS_API_KEY": "test-key"}):
            client = IsaacusClient()
        mock_cls.assert_called_once_with(
            api_key="test-key", timeout=120.0, max_retries=3,
        )

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_explicit_key_overrides_env(self, mock_cls):
        with patch.dict(os.environ, {"ISAACUS_API_KEY": "env-key"}):
            client = IsaacusClient(api_key="explicit-key")
        mock_cls.assert_called_once_with(
            api_key="explicit-key", timeout=120.0, max_retries=3,
        )


class TestIsaacusClientEnrich(unittest.TestCase):
    """Test the enrich() wrapper."""

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_enrich_delegates_to_sdk(self, mock_cls):
        mock_sdk = MagicMock()
        mock_cls.return_value = mock_sdk

        # Build a fake response with pydantic-like objects
        mock_result = MagicMock()
        mock_result.index = 0
        mock_result.document.model_dump.return_value = {"type": "contract", "text": "hello"}
        mock_sdk.enrichments.create.return_value = MagicMock(
            results=[mock_result]
        )

        with patch.dict(os.environ, {"ISAACUS_API_KEY": "k"}):
            client = IsaacusClient()
        result = client.enrich(["hello"], overflow_strategy="auto")

        mock_sdk.enrichments.create.assert_called_once_with(
            model="kanon-2-enricher",
            texts=["hello"],
            overflow_strategy="auto",
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["type"], "contract")


class TestIsaacusClientClassify(unittest.TestCase):
    """Test the classify() wrapper."""

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_classify_delegates_to_sdk(self, mock_cls):
        mock_sdk = MagicMock()
        mock_cls.return_value = mock_sdk

        c0 = MagicMock(index=0, score=0.9)
        c1 = MagicMock(index=1, score=0.2)
        mock_sdk.classifications.universal.create.return_value = MagicMock(
            classifications=[c1, c0],  # out of order to test sorting
        )

        with patch.dict(os.environ, {"ISAACUS_API_KEY": "k"}):
            client = IsaacusClient()
        result = client.classify("{IS test}", ["a", "b"], is_iql=True)

        mock_sdk.classifications.universal.create.assert_called_once_with(
            model="kanon-universal-classifier",
            query="{IS test}",
            texts=["a", "b"],
            is_iql=True,
        )
        self.assertEqual(result[0]["index"], 0)
        self.assertEqual(result[0]["score"], 0.9)
        self.assertEqual(result[1]["index"], 1)


class TestIsaacusClientEmbed(unittest.TestCase):
    """Test embed_documents() and embed_query()."""

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_embed_documents(self, mock_cls):
        mock_sdk = MagicMock()
        mock_cls.return_value = mock_sdk

        e0 = MagicMock(index=0, embedding=[0.1, 0.2])
        e1 = MagicMock(index=1, embedding=[0.3, 0.4])
        mock_sdk.embeddings.create.return_value = MagicMock(embeddings=[e1, e0])

        with patch.dict(os.environ, {"ISAACUS_API_KEY": "k"}):
            client = IsaacusClient()
        vecs = client.embed_documents(["a", "b"], dimensions=512)

        mock_sdk.embeddings.create.assert_called_once_with(
            model="kanon-2-embedder",
            texts=["a", "b"],
            task="retrieval/document",
            dimensions=512,
        )
        self.assertEqual(vecs, [[0.1, 0.2], [0.3, 0.4]])

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_embed_query(self, mock_cls):
        mock_sdk = MagicMock()
        mock_cls.return_value = mock_sdk

        e0 = MagicMock(index=0, embedding=[0.5, 0.6])
        mock_sdk.embeddings.create.return_value = MagicMock(embeddings=[e0])

        with patch.dict(os.environ, {"ISAACUS_API_KEY": "k"}):
            client = IsaacusClient()
        vec = client.embed_query("hello", dimensions=256)

        self.assertEqual(vec, [0.5, 0.6])
        mock_sdk.embeddings.create.assert_called_once_with(
            model="kanon-2-embedder",
            texts="hello",
            task="retrieval/query",
            dimensions=256,
        )


class TestIsaacusClientRerank(unittest.TestCase):
    """Test the rerank() wrapper."""

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_rerank(self, mock_cls):
        mock_sdk = MagicMock()
        mock_cls.return_value = mock_sdk

        r0 = MagicMock(index=1, score=0.95)
        r1 = MagicMock(index=0, score=0.3)
        mock_sdk.rerankings.create.return_value = MagicMock(results=[r0, r1])

        with patch.dict(os.environ, {"ISAACUS_API_KEY": "k"}):
            client = IsaacusClient()
        result = client.rerank("query", ["a", "b"])

        self.assertEqual(result[0]["index"], 1)
        self.assertEqual(result[0]["score"], 0.95)


class TestIsaacusClientExtractAnswers(unittest.TestCase):
    """Test the extract_answers() wrapper."""

    @patch("agentic_legal_rag.enrichment.client.isaacus.Isaacus")
    def test_extract_answers(self, mock_cls):
        mock_sdk = MagicMock()
        mock_cls.return_value = mock_sdk

        ext = MagicMock()
        ext.model_dump.return_value = {
            "index": 0,
            "answers": [{"text": "yes", "start": 0, "end": 3, "score": 0.9}],
            "inextractability_score": 0.1,
        }
        mock_sdk.extractions.qa.create.return_value = MagicMock(extractions=[ext])

        with patch.dict(os.environ, {"ISAACUS_API_KEY": "k"}):
            client = IsaacusClient()
        result = client.extract_answers("q?", ["text"], ignore_inextractability=True)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["answers"][0]["text"], "yes")


# ------------------------------------------------------------------
# Enricher pipeline tests
# ------------------------------------------------------------------

class TestLoadDocumentText(unittest.TestCase):
    """Test load_document_text concatenation and offset tracking."""

    def test_concatenates_pages_with_markers(self):
        with TemporaryDirectory() as tmp:
            compiled = _make_compiled_dir(Path(tmp))
            text, offsets = load_document_text(compiled, "doc-001")

        self.assertIn("# Page 1", text)
        self.assertIn("---PAGE 2---", text)
        self.assertIn("# Page 2", text)
        self.assertIn(1, offsets)
        self.assertIn(2, offsets)
        # Page 1 starts at offset 0
        self.assertEqual(offsets[1][0], 0)
        # Page 2 starts after page 1 + separator
        self.assertGreater(offsets[2][0], offsets[1][1])

    def test_empty_dir(self):
        with TemporaryDirectory() as tmp:
            Path(tmp, "compiled", "empty-doc", "pages").mkdir(parents=True)
            text, offsets = load_document_text(Path(tmp, "compiled"), "empty-doc")
        self.assertEqual(text, "")
        self.assertEqual(offsets, {})


class TestParseIlgsToMetadata(unittest.TestCase):
    """Test extraction of document-level metadata from ILGS."""

    def test_extracts_core_fields(self):
        meta = parse_ilgs_to_metadata(SAMPLE_ILGS_DOC)
        self.assertEqual(meta["doc_type"], "contract")
        self.assertEqual(meta["jurisdiction"], "GB")
        self.assertEqual(meta["title"], "This Agreement")
        self.assertEqual(len(meta["parties"]), 2)
        self.assertEqual(meta["parties"][0]["role"], "buyer")
        self.assertEqual(len(meta["dates"]), 1)
        self.assertEqual(meta["dates"][0]["value"], "2024-01-01")
        self.assertEqual(len(meta["cited_documents"]), 1)
        self.assertEqual(len(meta["defined_terms"]), 1)

    def test_handles_empty_doc(self):
        meta = parse_ilgs_to_metadata({
            "text": "",
            "type": "other",
            "persons": [],
            "dates": [],
            "external_documents": [],
            "terms": [],
        })
        self.assertEqual(meta["doc_type"], "other")
        self.assertEqual(meta["parties"], [])
        self.assertEqual(meta["dates"], [])


class TestParseIlgsToEntities(unittest.TestCase):
    """Test entity extraction and page mapping."""

    def test_extracts_entities_with_pages(self):
        page_offsets = {1: (0, 40), 2: (50, 100)}
        entities = parse_ilgs_to_entities(SAMPLE_ILGS_DOC, page_offsets)

        # Should have persons, locations, dates, external_documents, terms
        entity_types = {e["entity_type"] for e in entities}
        self.assertIn("person", entity_types)
        self.assertIn("location", entity_types)
        self.assertIn("date", entity_types)
        self.assertIn("external_document", entity_types)
        self.assertIn("term", entity_types)

        # Persons at offsets 42-52 and 57-65 should map to page 2 (50-100)
        person_entities = [e for e in entities if e["entity_type"] == "person"]
        self.assertEqual(len(person_entities), 2)
        # Per:1 at 42-52 spans both page 1 (0-40) at 40 boundary and page 2 (50-100)
        # Actually 42 > 40, so it starts in the gap. But mention 42-52: 42 < 100 and 52 > 50 -> page 2
        self.assertIn(2, person_entities[0]["pages"])

    def test_empty_offsets(self):
        entities = parse_ilgs_to_entities(SAMPLE_ILGS_DOC, {})
        for e in entities:
            self.assertEqual(e["pages"], [])


class TestEnrichAllDocuments(unittest.TestCase):
    """Test the enrich_all_documents orchestrator with mocked client."""

    def test_enriches_and_writes_files(self):
        with TemporaryDirectory() as tmp:
            compiled = _make_compiled_dir(Path(tmp))

            mock_client = MagicMock(spec=IsaacusClient)
            mock_client.enrich.return_value = [SAMPLE_ILGS_DOC]

            enrich_all_documents(mock_client, compiled, ["doc-001"])

            doc_dir = compiled / "doc-001"

            # enriched.json written
            self.assertTrue((doc_dir / "enriched.json").exists())
            enriched = json.loads((doc_dir / "enriched.json").read_text())
            self.assertEqual(enriched["type"], "contract")

            # metadata.json written
            self.assertTrue((doc_dir / "metadata.json").exists())
            meta = json.loads((doc_dir / "metadata.json").read_text())
            self.assertEqual(meta["doc_type"], "contract")

            # entities.jsonl written
            self.assertTrue((doc_dir / "entities.jsonl").exists())

            # document.json updated with metadata
            doc_json = json.loads((doc_dir / "document.json").read_text())
            self.assertEqual(doc_json["doc_type"], "contract")

    def test_continues_on_batch_error(self):
        """When the batch call fails, falls back to individual calls."""
        with TemporaryDirectory() as tmp:
            compiled = _make_compiled_dir(Path(tmp))

            mock_client = MagicMock(spec=IsaacusClient)
            # First (batch) call fails, individual fallback succeeds
            mock_client.enrich.side_effect = [
                RuntimeError("batch fail"),
                [SAMPLE_ILGS_DOC],
            ]

            enrich_all_documents(mock_client, compiled, ["doc-001"])

            # Two calls: the failing batch + the individual fallback
            self.assertEqual(mock_client.enrich.call_count, 2)

            doc_dir = compiled / "doc-001"
            self.assertTrue((doc_dir / "enriched.json").exists())


# ------------------------------------------------------------------
# Classifier pipeline tests
# ------------------------------------------------------------------

class TestClassifyDocument(unittest.TestCase):
    """Test classify_document with mocked client."""

    def test_classifies_pages(self):
        mock_client = MagicMock(spec=IsaacusClient)
        # Return high scores for first concept, low for others
        def classify_side_effect(query, texts, is_iql=True):
            if "confidentiality" in query:
                return [
                    {"index": 0, "score": 0.85},
                    {"index": 1, "score": 0.3},
                ]
            return [
                {"index": 0, "score": 0.1},
                {"index": 1, "score": 0.1},
            ]

        mock_client.classify.side_effect = classify_side_effect

        page_texts = ["Confidential info here", "General content"]
        page_numbers = [1, 2]

        result = classify_document(
            mock_client, page_texts, page_numbers,
            CONCEPT_QUERIES, threshold=0.5,
        )

        # Page 1 should have confidentiality tag
        self.assertIn("confidentiality", result[1])
        self.assertAlmostEqual(result[1]["confidentiality"], 0.85)
        # Page 2 should NOT have confidentiality tag (0.3 < 0.5)
        self.assertNotIn("confidentiality", result[2])

    def test_skips_empty_texts(self):
        mock_client = MagicMock(spec=IsaacusClient)
        mock_client.classify.return_value = [{"index": 0, "score": 0.7}]

        page_texts = ["", "Has content", "   "]
        page_numbers = [1, 2, 3]

        result = classify_document(
            mock_client, page_texts, page_numbers,
            [("test_concept", "{IS test}", True)], threshold=0.5,
        )

        # Only page 2 (index 0 in filtered list) should have the tag
        self.assertIn("test_concept", result[2])
        self.assertEqual(result[1], {})
        self.assertEqual(result[3], {})


class TestClassifyAllDocuments(unittest.TestCase):
    """Test classify_all_documents orchestrator."""

    def test_writes_concept_tags(self):
        with TemporaryDirectory() as tmp:
            compiled = _make_compiled_dir(Path(tmp))

            mock_client = MagicMock(spec=IsaacusClient)
            mock_client.classify.return_value = [
                {"index": 0, "score": 0.9},
                {"index": 1, "score": 0.8},
            ]

            classify_all_documents(mock_client, compiled, ["doc-001"])

            doc_dir = compiled / "doc-001"

            # concept_tags.json written
            self.assertTrue((doc_dir / "concept_tags.json").exists())

            # Page JSONs updated
            page1 = json.loads((doc_dir / "pages" / "1.json").read_text())
            self.assertIn("concept_tags", page1)
            # Should have tags for all concepts with score >= 0.5
            self.assertTrue(len(page1["concept_tags"]) > 0)

    def test_continues_on_document_error(self):
        """If classification fails for one doc, continues with the rest."""
        with TemporaryDirectory() as tmp:
            compiled = _make_compiled_dir(Path(tmp), "doc-001")
            # Also create doc-002
            _make_compiled_dir(Path(tmp), "doc-002")

            mock_client = MagicMock(spec=IsaacusClient)
            call_count = 0

            def classify_side_effect(query, texts, is_iql=True):
                nonlocal call_count
                call_count += 1
                # Fail for first 18 calls (doc-001's concepts), succeed for rest
                if call_count <= 18:
                    raise RuntimeError("fail")
                return [{"index": i, "score": 0.7} for i in range(len(texts))]

            mock_client.classify.side_effect = classify_side_effect

            # Should not raise
            classify_all_documents(mock_client, compiled, ["doc-001", "doc-002"])

            # doc-002 should have concept_tags
            doc2_dir = compiled / "doc-002"
            self.assertTrue((doc2_dir / "concept_tags.json").exists())


# ------------------------------------------------------------------
# Integration-style test (all mocked)
# ------------------------------------------------------------------

class TestEnrichmentIntegration(unittest.TestCase):
    """Test the full enrich + classify pipeline with mocks."""

    def test_full_pipeline(self):
        with TemporaryDirectory() as tmp:
            compiled = _make_compiled_dir(Path(tmp))

            mock_client = MagicMock(spec=IsaacusClient)
            mock_client.enrich.return_value = [SAMPLE_ILGS_DOC]
            mock_client.classify.return_value = [
                {"index": 0, "score": 0.8},
                {"index": 1, "score": 0.6},
            ]

            # Pass 2a
            enrich_all_documents(mock_client, compiled, ["doc-001"])
            # Pass 2b
            classify_all_documents(mock_client, compiled, ["doc-001"])

            doc_dir = compiled / "doc-001"

            # Verify all output files exist
            self.assertTrue((doc_dir / "enriched.json").exists())
            self.assertTrue((doc_dir / "metadata.json").exists())
            self.assertTrue((doc_dir / "entities.jsonl").exists())
            self.assertTrue((doc_dir / "concept_tags.json").exists())

            # Verify page JSONs have both enrichment and classification data
            page1 = json.loads((doc_dir / "pages" / "1.json").read_text())
            self.assertIn("doc_type", page1)
            self.assertEqual(page1["doc_type"], "contract")
            self.assertIn("concept_tags", page1)

            # Verify document.json is enriched
            doc_meta = json.loads((doc_dir / "document.json").read_text())
            self.assertEqual(doc_meta["doc_type"], "contract")
            self.assertEqual(doc_meta["jurisdiction"], "GB")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from agentic_legal_rag.config import load_config, load_local_env, with_submission_label
from agentic_legal_rag.ingestion.marker import (
    build_datalab_artifact_path,
    write_datalab_raw_artifact,
)
from agentic_legal_rag.ingestion.text import build_search_text
from agentic_legal_rag.models import Question
from agentic_legal_rag.submission import build_submission


class FakeAnswerer:
    def answer(self, question: Question):
        from agentic_legal_rag.models import AnswerResult

        if question.answer_type == "boolean":
            return AnswerResult(answer=True, citations=[("doc-1", 1)], notes=["fake"])
        return AnswerResult(answer="sample", citations=[("doc-1", 2)], notes=["fake"])


class ContractTests(unittest.TestCase):
    def test_build_submission_contract(self) -> None:
        config = load_config()
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_path = Path(tmp_dir) / "submission.json"
            temp_config = replace(config, submission_path=temp_path)
            questions = [Question(question_id="q1", text="Is this valid?", answer_type="boolean")]
            build_submission(temp_config, questions, FakeAnswerer())
            payload = json.loads(temp_path.read_text(encoding="utf-8"))
            self.assertIn("architecture_summary", payload)
            self.assertEqual(len(payload["answers"]), 1)
            answer = payload["answers"][0]
            self.assertEqual(answer["question_id"], "q1")
            self.assertIs(answer["answer"], True)
            self.assertEqual(answer["telemetry"]["retrieval"]["retrieved_chunk_pages"][0]["page_numbers"], [1])

    def test_with_submission_label_uses_distinct_output_dir(self) -> None:
        config = load_config()
        labeled = with_submission_label(config, "Smoke Run")
        expected_dir = f"artifacts/submissions/{config.phase}-smoke-run"
        self.assertEqual(str(labeled.submission_path), f"{expected_dir}/submission.json")
        self.assertEqual(str(labeled.code_archive_path), f"{expected_dir}/code_archive.zip")

    def test_load_config_architecture_summary(self) -> None:
        config = load_config()
        self.assertIn("Hybrid", config.architecture_summary)

    def test_load_local_env_sets_missing_values_without_overriding_existing(self) -> None:
        keys = ["DATALAB_API_KEY", "KEEP_ME"]
        previous = {key: os.environ.get(key) for key in keys}

        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(
                'DATALAB_API_KEY=test-key\nexport KEEP_ME=from-file\n',
                encoding="utf-8",
            )
            os.environ.pop("DATALAB_API_KEY", None)
            os.environ["KEEP_ME"] = "already-set"
            load_local_env(env_path)

            self.assertEqual(os.environ["DATALAB_API_KEY"], "test-key")
            self.assertEqual(os.environ["KEEP_ME"], "already-set")

        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_build_search_text_normalizes_case_ids(self) -> None:
        text = "A RB 010/2024 and C FI 123"
        result = build_search_text(text)
        self.assertIn("ARB", result)
        self.assertIn("CFI", result)

    def test_write_datalab_raw_artifact(self) -> None:
        class FakeResult:
            output_format = "markdown,chunks"
            status = "complete"
            page_count = 2
            parse_quality_score = 0.97
            runtime = 1.23
            versions = {"marker": "test"}
            metadata = {"page_stats": [{"page_id": 0, "num_blocks": 2}]}
            chunks = {"blocks": [{"page": 0, "markdown": "Alpha"}]}
            markdown = "<!-- page: 1 -->\nAlpha"

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "parser_raw" / "sample-doc.datalab.json"
            write_datalab_raw_artifact(FakeResult(), path)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["output_format"], "markdown,chunks")
        self.assertEqual(payload["page_count"], 2)
        self.assertIn("metadata", payload)
        self.assertIn("chunks", payload)

    def test_build_datalab_artifact_path(self) -> None:
        base_dir = Path("artifacts/runtime/warmup/parser_raw")
        self.assertEqual(
            build_datalab_artifact_path(base_dir, "sample-doc"),
            base_dir / "sample-doc.datalab.json",
        )
        self.assertIsNone(build_datalab_artifact_path(None, "sample-doc"))


if __name__ == "__main__":
    unittest.main()

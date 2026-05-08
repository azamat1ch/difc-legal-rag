from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    phase: str
    questions_path: Path
    docs_dir: Path
    working_dir: Path
    submission_path: Path
    code_archive_path: Path
    parser_artifacts_dir: Path
    architecture_summary: str
    model_name: str


def load_local_env(path: Path | None = None) -> None:
    env_path = path or Path(".env")
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


def load_config(phase: str = "final") -> RuntimeConfig:
    load_local_env()

    working_dir = Path("artifacts/runtime") / phase
    submission_dir = Path("artifacts/submissions") / phase

    # Final phase PDFs extracted directly into documents/, warmup used documents/files/
    if phase == "warmup":
        docs_dir = Path("data/raw") / phase / "documents" / "files"
    else:
        docs_dir = Path("data/raw") / phase / "documents"

    return RuntimeConfig(
        phase=phase,
        questions_path=Path("data/raw") / phase / "questions" / "questions.json",
        docs_dir=docs_dir,
        working_dir=working_dir,
        submission_path=submission_dir / "submission.json",
        code_archive_path=submission_dir / "code_archive.zip",
        parser_artifacts_dir=working_dir / "parser_raw",
        architecture_summary=_build_architecture_summary(),
        model_name="pipeline-v1",
    )


def with_submission_label(config: RuntimeConfig, label: str | None) -> RuntimeConfig:
    if not label:
        return config
    normalized = re.sub(r"[^a-z0-9._-]+", "-", label.strip().lower()).strip("-")
    if not normalized:
        return config
    submission_dir = Path("artifacts/submissions") / f"{config.phase}-{normalized}"
    return replace(
        config,
        submission_path=submission_dir / "submission.json",
        code_archive_path=submission_dir / "code_archive.zip",
    )


def _build_architecture_summary() -> str:
    return (
        "Hybrid legal RAG pipeline: Marker parsing, Kanon 2 enrichment, "
        "FTS5 + sqlite-vec retrieval with RRF fusion, LLM page selector, "
        "Answer Extractor hints, SGR answer generation."
    )

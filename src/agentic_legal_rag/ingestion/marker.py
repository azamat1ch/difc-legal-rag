from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..config import load_local_env

INGEST_COMMAND_TEMPLATE = "PYTHONPATH=src .venv/bin/python -m agentic_legal_rag ingest --phase {phase}"


def build_datalab_client() -> object:
    load_local_env()
    try:
        from datalab_sdk import DatalabClient
    except ImportError as exc:
        raise RuntimeError(
            "Datalab ingestion requires datalab-python-sdk. Install project dependencies before running ingestion."
        ) from exc

    api_key = os.getenv("DATALAB_API_KEY")
    if not api_key:
        raise RuntimeError("DATALAB_API_KEY is not set. Export it before running ingestion.")

    return DatalabClient(api_key=api_key)


def build_datalab_convert_options(mode: str) -> object:
    from datalab_sdk.models import ConvertOptions

    return ConvertOptions(
        mode=mode,
        output_format="markdown,chunks",
        paginate=True,
        include_markdown_in_chunks=True,
    )


def convert_pdf_to_datalab_artifact(
    client: object,
    pdf_path: Path,
    raw_artifact_path: Path | None = None,
    mode: str = "balanced",
) -> dict[str, Any]:
    result = client.convert(
        file_path=pdf_path,
        options=build_datalab_convert_options(mode),
    )
    if not result.success:
        detail = result.error or result.status or "unknown error"
        raise RuntimeError(f"Datalab conversion failed for {pdf_path.name}: {detail}")

    payload = serialize_datalab_result(result)
    if raw_artifact_path is not None:
        write_datalab_raw_artifact(payload, raw_artifact_path)
    return payload


def serialize_datalab_result(result: object) -> dict[str, Any]:
    return {
        "output_format": getattr(result, "output_format", None),
        "status": getattr(result, "status", None),
        "page_count": getattr(result, "page_count", None),
        "parse_quality_score": getattr(result, "parse_quality_score", None),
        "runtime": getattr(result, "runtime", None),
        "versions": getattr(result, "versions", None),
        "metadata": getattr(result, "metadata", None),
        "chunks": getattr(result, "chunks", None),
        "markdown": getattr(result, "markdown", None),
    }


def write_datalab_raw_artifact(payload: dict[str, Any] | object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = payload if isinstance(payload, dict) else serialize_datalab_result(payload)
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")


def load_datalab_raw_artifact(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_datalab_artifact_path(parser_artifacts_dir: Path | None, doc_id: str) -> Path | None:
    if parser_artifacts_dir is None:
        return None
    return parser_artifacts_dir / f"{doc_id}.datalab.json"


def build_ingest_command(phase: str) -> str:
    return INGEST_COMMAND_TEMPLATE.format(phase=phase)

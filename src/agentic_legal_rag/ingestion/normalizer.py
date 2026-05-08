from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..models import Block, DocumentMeta, EnrichedPageRecord, Section
from .text import build_search_text, markdown_to_plain_text, normalize_markdown
from .marker import load_datalab_raw_artifact


def normalize_all_documents(
    parser_artifacts_dir: Path,
    compiled_dir: Path,
    docs_dir: Path,
) -> list[str]:
    """Main entry point. For each *.datalab.json in parser_artifacts_dir:
    1. Load the raw artifact
    2. Extract all blocks with full metadata
    3. Group blocks by page -> build EnrichedPageRecord per page
    4. Group blocks into sections by section_hierarchy
    5. Write compiled/{doc_id}/ directory
    Returns list of doc_ids normalized."""
    compiled_dir.mkdir(parents=True, exist_ok=True)
    doc_ids: list[str] = []

    for artifact_path in sorted(parser_artifacts_dir.glob("*.datalab.json")):
        doc_id = artifact_path.name.removesuffix(".datalab.json")
        artifact = load_datalab_raw_artifact(artifact_path)

        doc_markdown_path: str | None = None
        candidate = docs_dir.parent / "docs" / f"{doc_id}.md"
        if candidate.exists():
            doc_markdown_path = str(candidate)

        normalize_document(
            doc_id=doc_id,
            artifact=artifact,
            compiled_dir=compiled_dir,
            doc_markdown_path=doc_markdown_path,
        )
        doc_ids.append(doc_id)

    return doc_ids


def normalize_document(
    doc_id: str,
    artifact: dict[str, Any],
    compiled_dir: Path,
    doc_markdown_path: str | None = None,
) -> DocumentMeta:
    """Normalize a single document."""
    blocks = extract_blocks(artifact)
    pages_map = group_blocks_by_page(blocks)
    sections = group_blocks_into_sections(blocks, doc_id)

    page_records: list[EnrichedPageRecord] = []
    for page_number in sorted(pages_map):
        page_blocks = pages_map[page_number]
        record = build_enriched_page_record(
            doc_id=doc_id,
            page_number=page_number,
            blocks=page_blocks,
            doc_markdown_path=doc_markdown_path,
        )
        page_records.append(record)

    page_count = artifact.get("page_count")
    if page_count is None or not isinstance(page_count, int):
        page_count = max(pages_map.keys()) if pages_map else 0

    meta = DocumentMeta(
        doc_id=doc_id,
        page_count=page_count,
        block_count=len(blocks),
        parse_quality_score=artifact.get("parse_quality_score"),
    )

    write_compiled_document(compiled_dir, doc_id, meta, page_records, blocks, sections)
    return meta


def extract_blocks(artifact: dict[str, Any]) -> list[Block]:
    """Extract all Block objects from artifact['chunks']['blocks']."""
    chunks = artifact.get("chunks")
    if not isinstance(chunks, dict):
        return []
    raw_blocks = chunks.get("blocks")
    if not isinstance(raw_blocks, list):
        return []
    return [build_block(raw) for raw in raw_blocks if isinstance(raw, dict)]


def build_block(raw: dict[str, Any]) -> Block:
    """Convert single raw block dict to Block. page_number = raw['page'] + 1."""
    page = raw.get("page", 0)
    if not isinstance(page, int):
        page = 0

    bbox = raw.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        bbox = None
    else:
        bbox = [float(v) for v in bbox]

    section_hierarchy = raw.get("section_hierarchy")
    if not isinstance(section_hierarchy, dict):
        section_hierarchy = {}

    return Block(
        block_id=str(raw.get("id", "")),
        block_type=str(raw.get("block_type", "Text")),
        page=page,
        page_number=page + 1,
        markdown=str(raw.get("markdown", "")),
        html=str(raw.get("html", "")),
        bbox=bbox,
        section_hierarchy={str(k): str(v) for k, v in section_hierarchy.items()},
        inference_failed=bool(raw.get("inference_failed", False)),
    )


def group_blocks_by_page(blocks: list[Block]) -> dict[int, list[Block]]:
    """Group blocks by page_number (1-indexed)."""
    pages: dict[int, list[Block]] = {}
    for block in blocks:
        pages.setdefault(block.page_number, []).append(block)
    return pages


def group_blocks_into_sections(blocks: list[Block], doc_id: str) -> list[Section]:
    """Group blocks by section_hierarchy parent.
    - Blocks with section_hierarchy["1"] == some_id are children of that SectionHeader
    - SectionHeader blocks with no children form their own section
    - Blocks with empty section_hierarchy that are NOT SectionHeader -> "__root__" section
    """
    # Index SectionHeader blocks by their block_id for heading_text lookup
    header_blocks: dict[str, Block] = {}
    for block in blocks:
        if block.block_type == "SectionHeader":
            header_blocks[block.block_id] = block

    # Collect children per section_id
    section_children: dict[str, list[Block]] = {}
    headers_with_children: set[str] = set()

    for block in blocks:
        hierarchy = block.section_hierarchy
        if hierarchy:
            # Use the deepest (highest depth key) parent as the section parent
            max_depth = max(hierarchy.keys(), key=lambda k: int(k) if k.isdigit() else 0)
            parent_id = hierarchy[max_depth]
            section_children.setdefault(parent_id, []).append(block)
            headers_with_children.add(parent_id)
        elif block.block_type != "SectionHeader":
            # Orphan non-header block -> root section
            section_children.setdefault("__root__", []).append(block)
        # SectionHeader with no hierarchy and not referenced as parent
        # will be handled below

    # SectionHeader blocks that have no children and no hierarchy -> own section
    for block_id, block in header_blocks.items():
        if block_id not in headers_with_children and not block.section_hierarchy:
            section_children.setdefault(block_id, []).append(block)

    # Build Section objects
    sections: list[Section] = []
    for section_id, child_blocks in section_children.items():
        if section_id == "__root__":
            heading_text = ""
        elif section_id in header_blocks:
            heading_text = header_blocks[section_id].markdown
        else:
            heading_text = ""

        page_numbers = sorted({b.page_number for b in child_blocks})
        markdown = "\n\n".join(b.markdown for b in child_blocks if b.markdown)

        sections.append(
            Section(
                section_id=section_id,
                heading_text=heading_text,
                blocks=tuple(child_blocks),
                doc_id=doc_id,
                page_numbers=tuple(page_numbers),
                markdown=markdown,
            )
        )

    return sections


def classify_page_role(blocks: list[Block]) -> str:
    """Heuristic: all PageHeader->"header", >50% Table->"table",
    signature patterns->"signature", majority ListGroup->"annex", else->"body"."""
    if not blocks:
        return "body"

    type_counts: dict[str, int] = {}
    for block in blocks:
        type_counts[block.block_type] = type_counts.get(block.block_type, 0) + 1

    total = len(blocks)

    # All PageHeader -> header
    if type_counts.get("PageHeader", 0) == total:
        return "header"

    # >50% Table -> table
    if type_counts.get("Table", 0) > total / 2:
        return "table"

    # Signature patterns: check for signature-related text
    combined_text = " ".join(b.markdown for b in blocks).lower()
    signature_patterns = [
        r"\bsigned\b",
        r"\bsignature\b",
        r"\bfor and on behalf\b",
        r"\bwitness\b.*\bhand\b",
    ]
    signature_hits = sum(1 for p in signature_patterns if re.search(p, combined_text))
    if signature_hits >= 2:
        return "signature"

    # Majority ListGroup -> annex
    if type_counts.get("ListGroup", 0) > total / 2:
        return "annex"

    return "body"


def build_enriched_page_record(
    doc_id: str,
    page_number: int,
    blocks: list[Block],
    doc_markdown_path: str | None = None,
) -> EnrichedPageRecord:
    """Build from blocks. Reuse text normalization from text.py."""
    page_markdown = "\n\n".join(b.markdown for b in blocks if b.markdown)
    normalized_md = normalize_markdown(page_markdown)
    plain_text = markdown_to_plain_text(normalized_md)
    search_text = build_search_text(plain_text)
    page_role = classify_page_role(blocks)

    serialized_blocks = [asdict(b) for b in blocks]

    return EnrichedPageRecord(
        doc_id=doc_id,
        page_number=page_number,
        plain_text=plain_text,
        search_text=search_text,
        markdown=normalized_md,
        blocks=serialized_blocks,
        block_count=len(blocks),
        page_role=page_role,
        parser="marker",
        doc_markdown_path=doc_markdown_path,
    )


def write_compiled_document(
    compiled_dir: Path,
    doc_id: str,
    meta: DocumentMeta,
    page_records: list[EnrichedPageRecord],
    blocks: list[Block],
    sections: list[Section],
) -> None:
    """Write: document.json, blocks.jsonl, sections.json, pages/{n}.json"""
    doc_dir = compiled_dir / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    # document.json
    (doc_dir / "document.json").write_text(
        json.dumps(asdict(meta), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # blocks.jsonl — one JSON object per line
    lines = [json.dumps(asdict(b), ensure_ascii=False) for b in blocks]
    (doc_dir / "blocks.jsonl").write_text(
        "\n".join(lines) + "\n" if lines else "",
        encoding="utf-8",
    )

    # sections.json
    sections_data = []
    for section in sections:
        section_dict = {
            "section_id": section.section_id,
            "heading_text": section.heading_text,
            "doc_id": section.doc_id,
            "page_numbers": list(section.page_numbers),
            "markdown": section.markdown,
            "block_ids": [b.block_id for b in section.blocks],
        }
        sections_data.append(section_dict)
    (doc_dir / "sections.json").write_text(
        json.dumps(sections_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # pages/{n}.json
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    for record in page_records:
        page_path = pages_dir / f"{record.page_number}.json"
        page_path.write_text(
            json.dumps(asdict(record), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .client import IsaacusClient

ENRICHER_BATCH_SIZE = 8  # Kanon Enricher maximum texts per call


# ------------------------------------------------------------------
# Public orchestrator
# ------------------------------------------------------------------

def enrich_all_documents(
    client: IsaacusClient,
    compiled_dir: Path,
    doc_ids: list[str],
    batch_size: int = ENRICHER_BATCH_SIZE,
) -> None:
    """Run Kanon 2 Enricher on all documents in batches.

    For each document the full text is loaded (all pages concatenated),
    sent to the enricher, and the results are written back to the
    compiled directory.
    """
    total = len(doc_ids)
    # We batch documents (not pages) for the enricher call
    for batch_start in range(0, total, batch_size):
        batch_ids = doc_ids[batch_start : batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size
        print(
            f"Enriching batch {batch_num}/{total_batches} "
            f"({len(batch_ids)} docs)...",
            file=sys.stderr,
        )

        texts: list[str] = []
        page_offsets_per_doc: list[dict[int, tuple[int, int]]] = []

        for doc_id in batch_ids:
            text, offsets = load_document_text(compiled_dir, doc_id)
            texts.append(text)
            page_offsets_per_doc.append(offsets)

        try:
            ilgs_docs = client.enrich(texts, overflow_strategy="auto")
        except Exception as exc:
            print(f"  ERROR enriching batch {batch_num}: {exc}", file=sys.stderr)
            # Try documents individually so one failure doesn't lose the whole batch
            for i, doc_id in enumerate(batch_ids):
                _enrich_single_fallback(
                    client, compiled_dir, doc_id, texts[i], page_offsets_per_doc[i],
                )
            continue

        for i, doc_id in enumerate(batch_ids):
            _write_enrichment_results(
                compiled_dir, doc_id, ilgs_docs[i], page_offsets_per_doc[i],
            )

    print("Enrichment complete.", file=sys.stderr)


# ------------------------------------------------------------------
# Text loading
# ------------------------------------------------------------------

def load_document_text(
    compiled_dir: Path, doc_id: str,
) -> tuple[str, dict[int, tuple[int, int]]]:
    """Concatenate all pages' markdown with page-boundary markers.

    Returns ``(full_text, page_offsets)`` where *page_offsets* maps
    ``page_number -> (char_start, char_end)`` into *full_text*.
    """
    pages_dir = compiled_dir / doc_id / "pages"
    if not pages_dir.is_dir():
        return "", {}

    page_files = sorted(pages_dir.glob("*.json"), key=lambda p: int(p.stem))
    parts: list[str] = []
    offsets: dict[int, tuple[int, int]] = {}
    cursor = 0

    for pf in page_files:
        page_data = json.loads(pf.read_text(encoding="utf-8"))
        page_num = int(pf.stem)
        md = page_data.get("markdown", "")

        if parts:
            separator = f"\n\n---PAGE {page_num}---\n\n"
            parts.append(separator)
            cursor += len(separator)

        start = cursor
        parts.append(md)
        cursor += len(md)
        offsets[page_num] = (start, cursor)

    full_text = "".join(parts)
    return full_text, offsets


# ------------------------------------------------------------------
# ILGS parsing helpers
# ------------------------------------------------------------------

def parse_ilgs_to_metadata(ilgs_doc: dict[str, Any]) -> dict[str, Any]:
    """Extract document-level metadata from an ILGS document dict."""
    text = ilgs_doc.get("text", "")

    meta: dict[str, Any] = {
        "doc_type": ilgs_doc.get("type"),
        "jurisdiction": ilgs_doc.get("jurisdiction"),
    }

    # Title / subtitle
    title_span = ilgs_doc.get("title")
    if title_span:
        meta["title"] = text[title_span["start"]:title_span["end"]]

    subtitle_span = ilgs_doc.get("subtitle")
    if subtitle_span:
        meta["subtitle"] = text[subtitle_span["start"]:subtitle_span["end"]]

    # Parties (persons)
    persons = ilgs_doc.get("persons", [])
    parties: list[dict[str, Any]] = []
    judges: list[str] = []
    for person in persons:
        name_span = person.get("name", {})
        name = text[name_span.get("start", 0):name_span.get("end", 0)] if name_span else ""
        entry = {
            "id": person.get("id"),
            "name": name,
            "type": person.get("type"),
            "role": person.get("role"),
        }
        parties.append(entry)
        if person.get("role") == "enacting_authority" and person.get("type") == "natural":
            judges.append(name)
    meta["parties"] = parties
    meta["judges"] = judges

    # Dates
    dates = ilgs_doc.get("dates", [])
    date_entries: list[dict[str, str]] = []
    for d in dates:
        date_entries.append({
            "value": d.get("value", ""),
            "type": d.get("type", ""),
        })
    meta["dates"] = date_entries

    # Cited / external documents
    ext_docs = ilgs_doc.get("external_documents", [])
    cited: list[dict[str, Any]] = []
    for ed in ext_docs:
        name_span = ed.get("name", {})
        name = text[name_span.get("start", 0):name_span.get("end", 0)] if name_span else ""
        cited.append({
            "id": ed.get("id"),
            "name": name,
            "type": ed.get("type"),
            "jurisdiction": ed.get("jurisdiction"),
            "reception": ed.get("reception"),
        })
    meta["cited_documents"] = cited

    # Defined terms
    terms = ilgs_doc.get("terms", [])
    defined: list[dict[str, str]] = []
    for t in terms:
        name_span = t.get("name", {})
        meaning_span = t.get("meaning", {})
        defined.append({
            "id": t.get("id"),
            "name": text[name_span.get("start", 0):name_span.get("end", 0)] if name_span else "",
            "meaning": text[meaning_span.get("start", 0):meaning_span.get("end", 0)] if meaning_span else "",
        })
    meta["defined_terms"] = defined

    return meta


def parse_ilgs_to_entities(
    ilgs_doc: dict[str, Any],
    page_offsets: dict[int, tuple[int, int]],
) -> list[dict[str, Any]]:
    """Extract entities and map each to pages using character offsets.

    Returns a flat list of entity dicts, each with a ``pages`` field
    indicating which page numbers the entity appears on.
    """
    text = ilgs_doc.get("text", "")
    entities: list[dict[str, Any]] = []

    # Persons
    for person in ilgs_doc.get("persons", []):
        pages = _mentions_to_pages(person.get("mentions", []), page_offsets)
        name_span = person.get("name", {})
        entities.append({
            "entity_type": "person",
            "id": person.get("id"),
            "name": text[name_span.get("start", 0):name_span.get("end", 0)] if name_span else "",
            "person_type": person.get("type"),
            "role": person.get("role"),
            "pages": pages,
        })

    # Locations
    for loc in ilgs_doc.get("locations", []):
        pages = _mentions_to_pages(loc.get("mentions", []), page_offsets)
        name_span = loc.get("name", {})
        entities.append({
            "entity_type": "location",
            "id": loc.get("id"),
            "name": text[name_span.get("start", 0):name_span.get("end", 0)] if name_span else "",
            "location_type": loc.get("type"),
            "pages": pages,
        })

    # Dates
    for date in ilgs_doc.get("dates", []):
        pages = _mentions_to_pages(date.get("mentions", []), page_offsets)
        entities.append({
            "entity_type": "date",
            "value": date.get("value"),
            "date_type": date.get("type"),
            "pages": pages,
        })

    # External documents
    for ed in ilgs_doc.get("external_documents", []):
        pages = _mentions_to_pages(ed.get("mentions", []), page_offsets)
        name_span = ed.get("name", {})
        entities.append({
            "entity_type": "external_document",
            "id": ed.get("id"),
            "name": text[name_span.get("start", 0):name_span.get("end", 0)] if name_span else "",
            "doc_type": ed.get("type"),
            "reception": ed.get("reception"),
            "pages": pages,
        })

    # Terms
    for term in ilgs_doc.get("terms", []):
        pages = _mentions_to_pages(term.get("mentions", []), page_offsets)
        name_span = term.get("name", {})
        entities.append({
            "entity_type": "term",
            "id": term.get("id"),
            "name": text[name_span.get("start", 0):name_span.get("end", 0)] if name_span else "",
            "pages": pages,
        })

    return entities


def parse_ilgs_to_article_references(
    ilgs_doc: dict[str, Any],
    page_offsets: dict[int, tuple[int, int]],
) -> dict[int, list[str]]:
    """Extract pinpoints and crossreferences, map to pages.

    Returns ``{page_number: [ref_text, ...]}`` where each ref_text is the
    literal span text (e.g. "Article 20(2)", "Clause 4(a)").
    """
    text = ilgs_doc.get("text", "")
    spans: list[tuple[int, int]] = []

    # Pinpoints from external documents
    for ed in ilgs_doc.get("external_documents", []):
        for pp in ed.get("pinpoints", []):
            s, e = pp.get("start", 0), pp.get("end", 0)
            if e > s:
                spans.append((s, e))

    # Crossreferences
    for xref in ilgs_doc.get("crossreferences", []):
        span = xref.get("span", {})
        s, e = span.get("start", 0), span.get("end", 0)
        if e > s:
            spans.append((s, e))

    # Map spans to pages and extract text
    page_refs: dict[int, list[str]] = {}
    for s, e in spans:
        ref_text = text[s:e].strip().rstrip(",;.")
        if not ref_text:
            continue
        for page_num, (p_start, p_end) in page_offsets.items():
            if s < p_end and e > p_start:
                page_refs.setdefault(page_num, []).append(ref_text)

    # Deduplicate per page preserving order
    for page_num in page_refs:
        seen: set[str] = set()
        deduped: list[str] = []
        for ref in page_refs[page_num]:
            if ref not in seen:
                seen.add(ref)
                deduped.append(ref)
        page_refs[page_num] = deduped

    return page_refs


def extract_article_references_from_enriched(
    compiled_dir: Path,
    doc_ids: list[str],
) -> int:
    """Post-process existing enriched.json to extract article_references.

    No API call needed — purely local file processing.
    Returns total number of references extracted.
    """
    total_refs = 0
    for doc_id in doc_ids:
        enriched_path = compiled_dir / doc_id / "enriched.json"
        if not enriched_path.exists():
            continue

        ilgs_doc = json.loads(enriched_path.read_text(encoding="utf-8"))
        _text, page_offsets = load_document_text(compiled_dir, doc_id)
        if not page_offsets:
            continue

        page_refs = parse_ilgs_to_article_references(ilgs_doc, page_offsets)

        pages_dir = compiled_dir / doc_id / "pages"
        if not pages_dir.is_dir():
            continue

        for page_path in pages_dir.glob("*.json"):
            page_num = int(page_path.stem)
            page_data = json.loads(page_path.read_text(encoding="utf-8"))
            refs = page_refs.get(page_num, [])
            page_data["article_references"] = refs
            page_path.write_text(
                json.dumps(page_data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            total_refs += len(refs)

    return total_refs


def _mentions_to_pages(
    mentions: list[dict[str, int]],
    page_offsets: dict[int, tuple[int, int]],
) -> list[int]:
    """Map a list of mention spans to page numbers."""
    pages: set[int] = set()
    for mention in mentions:
        m_start = mention.get("start", 0)
        m_end = mention.get("end", 0)
        for page_num, (p_start, p_end) in page_offsets.items():
            if m_start < p_end and m_end > p_start:
                pages.add(page_num)
    return sorted(pages)


# ------------------------------------------------------------------
# Writing results
# ------------------------------------------------------------------

def map_entities_to_pages(pages_dir: Path, entities: list[dict[str, Any]]) -> None:
    """Update each pages/{n}.json with entities found on that page."""
    # Build a map: page_number -> list of entities
    page_entities: dict[int, list[dict[str, Any]]] = {}
    for entity in entities:
        for page_num in entity.get("pages", []):
            page_entities.setdefault(page_num, []).append(entity)

    for page_num, ents in page_entities.items():
        page_path = pages_dir / f"{page_num}.json"
        if not page_path.exists():
            continue
        page_data = json.loads(page_path.read_text(encoding="utf-8"))
        page_data["entities"] = ents
        page_path.write_text(
            json.dumps(page_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def update_document_meta(
    compiled_dir: Path, doc_id: str, metadata: dict[str, Any],
) -> None:
    """Update document.json with enrichment fields."""
    doc_json_path = compiled_dir / doc_id / "document.json"
    if not doc_json_path.exists():
        return
    doc_data = json.loads(doc_json_path.read_text(encoding="utf-8"))
    doc_data.update(metadata)
    doc_json_path.write_text(
        json.dumps(doc_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_enrichment_results(
    compiled_dir: Path,
    doc_id: str,
    ilgs_doc: dict[str, Any],
    page_offsets: dict[int, tuple[int, int]],
) -> None:
    """Write all enrichment artefacts for a single document."""
    doc_dir = compiled_dir / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    # enriched.json  — raw ILGS output
    (doc_dir / "enriched.json").write_text(
        json.dumps(ilgs_doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # metadata.json  — extracted doc-level metadata
    metadata = parse_ilgs_to_metadata(ilgs_doc)
    (doc_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # entities.jsonl  — all entities with page locations
    entities = parse_ilgs_to_entities(ilgs_doc, page_offsets)
    entity_lines = [json.dumps(e, ensure_ascii=False) for e in entities]
    (doc_dir / "entities.jsonl").write_text(
        "\n".join(entity_lines) + "\n" if entity_lines else "",
        encoding="utf-8",
    )

    # Update document.json with doc_type, jurisdiction, etc.
    update_document_meta(compiled_dir, doc_id, metadata)

    # Extract article references from pinpoints + crossreferences
    page_article_refs = parse_ilgs_to_article_references(ilgs_doc, page_offsets)

    # Update per-page JSONs with entities, doc_type, and article_references
    pages_dir = doc_dir / "pages"
    if pages_dir.is_dir():
        map_entities_to_pages(pages_dir, entities)
        for page_path in pages_dir.glob("*.json"):
            page_data = json.loads(page_path.read_text(encoding="utf-8"))
            page_data["doc_type"] = metadata.get("doc_type")
            page_num = int(page_path.stem)
            page_data["article_references"] = page_article_refs.get(page_num, [])
            page_path.write_text(
                json.dumps(page_data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


def _enrich_single_fallback(
    client: IsaacusClient,
    compiled_dir: Path,
    doc_id: str,
    text: str,
    page_offsets: dict[int, tuple[int, int]],
) -> None:
    """Fallback: enrich a single document when the batch call failed."""
    try:
        ilgs_docs = client.enrich([text], overflow_strategy="auto")
        _write_enrichment_results(compiled_dir, doc_id, ilgs_docs[0], page_offsets)
    except Exception as exc:
        print(f"  ERROR enriching {doc_id}: {exc}", file=sys.stderr)

from __future__ import annotations

import json
import sys
from pathlib import Path

from .client import IsaacusClient

# Concept queries for the Universal Classifier.
# Each tuple is (concept_key, query, is_iql).
# IQL templates: use {IS <template>} syntax for built-in templates.
# Plain-text: use natural language for concepts without templates.
CONCEPT_QUERIES: list[tuple[str, str, bool]] = [
    # IQL templates (from docs.isaacus.com/iql/templates)
    ("confidentiality", "{IS confidentiality clause}", True),
    ("termination", "{IS termination clause}", True),
    ("indemnity", "{IS indemnity clause}", True),
    ("liability_limitation", "{IS liability limitation clause}", True),
    ("liability_cap", "{IS liability cap clause}", True),
    ("governing_law", "{IS governing law clause}", True),
    ("adr", "{IS adr clause}", True),
    ("choice_of_venue", "{IS choice of venue clause}", True),
    ("non_compete", "{IS non-compete clause}", True),
    ("payment", "{IS payment clause}", True),
    ("ip_assignment", "{IS ip assignment or license}", True),
    ("representation_warranty", "{IS representation or warranty clause}", True),
    ("remedial", "{IS remedial clause}", True),
    ("force_majeure_termination", "{IS force majeure termination clause}", True),
    ("force_majeure_liability", "{IS force majeure liability limitation clause}", True),
    # Plain-text queries (no IQL template available)
    ("judgment_ruling", "judgment, ruling, or decision of the court", False),
    ("costs_order", "order regarding costs or expenses", False),
    ("procedural_order", "procedural order or direction", False),
    ("penalty", "penalty, fine, or sanction provision", False),
    ("definitions", "definitions or interpretation section", False),
    ("statutory_provision", "statutory or legislative provision", False),
]


# ------------------------------------------------------------------
# Public orchestrator
# ------------------------------------------------------------------

def classify_all_documents(
    client: IsaacusClient,
    compiled_dir: Path,
    doc_ids: list[str],
    threshold: float = 0.5,
) -> None:
    """Run Universal Classifier on all documents' pages.

    For each document, loads page texts, classifies against every
    concept query, and writes concept tags back to compiled/.
    """
    total = len(doc_ids)
    for idx, doc_id in enumerate(doc_ids, 1):
        print(
            f"Classifying {doc_id} ({idx}/{total})...",
            file=sys.stderr,
        )

        page_texts, page_numbers = _load_page_texts(compiled_dir, doc_id)
        if not page_texts:
            print(f"  No pages found for {doc_id}, skipping.", file=sys.stderr)
            continue

        try:
            page_concepts = classify_document(
                client, page_texts, page_numbers, CONCEPT_QUERIES, threshold,
            )
        except Exception as exc:
            print(f"  ERROR classifying {doc_id}: {exc}", file=sys.stderr)
            continue

        _write_classification_results(compiled_dir, doc_id, page_concepts)

    print("Classification complete.", file=sys.stderr)


# ------------------------------------------------------------------
# Per-document classification
# ------------------------------------------------------------------

def classify_document(
    client: IsaacusClient,
    page_texts: list[str],
    page_numbers: list[int],
    concept_queries: list[tuple[str, str, bool]],
    threshold: float,
) -> dict[int, dict[str, float]]:
    """Classify one document's pages against all concept queries.

    Returns ``{page_number: {concept: score}}`` for scores > threshold.
    """
    # page_number -> concept -> score
    result: dict[int, dict[str, float]] = {pn: {} for pn in page_numbers}

    for concept_key, query, is_iql in concept_queries:
        # Filter out empty/whitespace-only texts for the API call
        valid_indices = [i for i, t in enumerate(page_texts) if t.strip()]
        if not valid_indices:
            continue

        valid_texts = [page_texts[i] for i in valid_indices]
        valid_page_numbers = [page_numbers[i] for i in valid_indices]

        try:
            classifications = client.classify(
                query=query, texts=valid_texts, is_iql=is_iql,
            )
        except Exception as exc:
            print(
                f"    WARN: classify failed for concept={concept_key}: {exc}",
                file=sys.stderr,
            )
            continue

        for cls in classifications:
            cls_index = cls["index"]
            score = cls["score"]
            if score >= threshold and cls_index < len(valid_page_numbers):
                page_num = valid_page_numbers[cls_index]
                result[page_num][concept_key] = round(score, 4)

    return result


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _load_page_texts(
    compiled_dir: Path, doc_id: str,
) -> tuple[list[str], list[int]]:
    """Load page markdown texts and corresponding page numbers."""
    pages_dir = compiled_dir / doc_id / "pages"
    if not pages_dir.is_dir():
        return [], []

    page_files = sorted(pages_dir.glob("*.json"), key=lambda p: int(p.stem))
    texts: list[str] = []
    numbers: list[int] = []
    for pf in page_files:
        page_data = json.loads(pf.read_text(encoding="utf-8"))
        texts.append(page_data.get("markdown", ""))
        numbers.append(int(pf.stem))
    return texts, numbers


def _write_classification_results(
    compiled_dir: Path,
    doc_id: str,
    page_concepts: dict[int, dict[str, float]],
) -> None:
    """Write concept tags to compiled/{doc_id}/ and update page JSONs."""
    doc_dir = compiled_dir / doc_id

    # concept_tags.json  — full map
    (doc_dir / "concept_tags.json").write_text(
        json.dumps(
            {str(k): v for k, v in page_concepts.items() if v},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # Update each page JSON
    pages_dir = doc_dir / "pages"
    if not pages_dir.is_dir():
        return
    for page_num, concepts in page_concepts.items():
        page_path = pages_dir / f"{page_num}.json"
        if not page_path.exists():
            continue
        page_data = json.loads(page_path.read_text(encoding="utf-8"))
        page_data["concept_tags"] = concepts if concepts else None
        page_path.write_text(
            json.dumps(page_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

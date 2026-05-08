#!/usr/bin/env python3
"""Load generated summaries into the retrieval DB and rebuild indexes.

1. Updates pages.retrieval_summary from the JSON file
2. Rebuilds FTS5 index (so summaries are searchable)
3. Optionally embeds summaries and stores as a new vector source

Usage:
    # Load summaries + rebuild FTS only (no embedding):
    python scripts/load_summaries.py

    # Load + rebuild FTS + embed summaries:
    python scripts/load_summaries.py --embed

    # Custom paths:
    python scripts/load_summaries.py --db artifacts/runtime/warmup/retrieval.sqlite3 \
        --summaries artifacts/runtime/warmup/page_summaries.json

Requires:
    ISAACUS_API_KEY (for --embed only)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import struct
import sys
from pathlib import Path

import sqlite_vec


def serialize_float32(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def load_summaries(db: sqlite3.Connection, summaries: list[dict]) -> int:
    """Update pages.retrieval_summary from summary dicts."""
    updated = 0
    for s in summaries:
        if s.get("error") or not s.get("summary"):
            continue
        result = db.execute(
            "UPDATE pages SET retrieval_summary = ? WHERE doc_id = ? AND page_number = ?",
            (s["summary"], s["doc_id"], s["page_number"]),
        )
        updated += result.rowcount
    db.commit()
    return updated


def rebuild_fts(db: sqlite3.Connection) -> None:
    """Rebuild the FTS5 index from the pages content table."""
    db.execute("INSERT INTO pages_fts(pages_fts) VALUES('rebuild')")
    db.commit()


def embed_summaries(
    db: sqlite3.Connection,
    embedding_dim: int = 1792,
    batch_size: int = 32,
) -> int:
    """Embed all non-empty retrieval_summaries and store in summary_vectors + summary_embeddings."""
    from agentic_legal_rag.enrichment.client import IsaacusClient

    client = IsaacusClient()

    # Create tables if they don't exist
    db.execute(
        f"""CREATE VIRTUAL TABLE IF NOT EXISTS summary_vectors USING vec0(
            page_rowid INTEGER PRIMARY KEY,
            embedding float[{embedding_dim}]
        )"""
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS summary_embeddings (
            rowid INTEGER PRIMARY KEY,
            doc_id TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            embedding BLOB NOT NULL
        )"""
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_summary_embeddings_doc ON summary_embeddings(doc_id)"
    )
    db.commit()

    # Clear existing summary embeddings
    db.execute("DELETE FROM summary_vectors")
    db.execute("DELETE FROM summary_embeddings")
    db.commit()

    # Fetch pages with summaries
    rows = db.execute(
        """SELECT rowid, doc_id, page_number, retrieval_summary, doc_type, title
           FROM pages WHERE retrieval_summary != '' AND retrieval_summary IS NOT NULL"""
    ).fetchall()

    if not rows:
        print("No summaries to embed", file=sys.stderr)
        return 0

    total = len(rows)
    num_batches = (total + batch_size - 1) // batch_size
    embedded = 0

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, total)
        batch = rows[start:end]

        print(
            f"  Embedding summaries batch {batch_idx + 1}/{num_batches} "
            f"({len(batch)} pages)...",
            file=sys.stderr,
        )

        # Build embedding texts: doc context + summary
        texts = []
        for _rowid, _doc_id, _page_number, summary, doc_type, title in batch:
            context_parts = [p for p in [doc_type, title] if p]
            context = " | ".join(context_parts) if context_parts else ""
            if context:
                texts.append(f"{context}\n{summary}")
            else:
                texts.append(summary)

        embeddings = client.embed_documents(texts, dimensions=embedding_dim)

        for i, row in enumerate(batch):
            emb_blob = serialize_float32(embeddings[i])
            db.execute(
                "INSERT INTO summary_vectors(page_rowid, embedding) VALUES (?, ?)",
                (row[0], emb_blob),
            )
            db.execute(
                "INSERT INTO summary_embeddings(rowid, doc_id, page_number, embedding) VALUES (?, ?, ?, ?)",
                (row[0], row[1], row[2], emb_blob),
            )

        embedded += len(batch)

    db.commit()
    return embedded


def main():
    parser = argparse.ArgumentParser(description="Load summaries into retrieval DB")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("artifacts/runtime/warmup/retrieval.sqlite3"),
        help="Path to retrieval DB",
    )
    parser.add_argument(
        "--summaries",
        type=Path,
        default=Path("artifacts/runtime/warmup/page_summaries.json"),
        help="Path to summaries JSON",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Also embed summaries (requires ISAACUS_API_KEY)",
    )
    args = parser.parse_args()

    if not args.summaries.exists():
        print(f"ERROR: summaries file not found: {args.summaries}")
        sys.exit(1)
    if not args.db.exists():
        print(f"ERROR: database not found: {args.db}")
        sys.exit(1)

    # Load summaries JSON
    with open(args.summaries) as f:
        summaries = json.load(f)

    valid = [s for s in summaries if s.get("summary") and not s.get("error")]
    print(f"Loaded {len(valid)}/{len(summaries)} valid summaries")

    # Connect to DB
    db = sqlite3.connect(str(args.db))
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)

    try:
        # Step 1: Load summaries
        updated = load_summaries(db, summaries)
        print(f"Updated {updated} pages with summaries")

        # Step 2: Rebuild FTS
        rebuild_fts(db)
        print("Rebuilt FTS5 index")

        # Verify
        count = db.execute(
            "SELECT COUNT(*) FROM pages WHERE retrieval_summary != ''"
        ).fetchone()[0]
        print(f"Pages with summaries: {count}/590")

        # Step 3: Embed summaries (optional)
        if args.embed:
            print("\nEmbedding summaries...")
            embedded = embed_summaries(db)
            print(f"Embedded {embedded} summaries")

    finally:
        db.close()

    print("\nDone!")


if __name__ == "__main__":
    main()

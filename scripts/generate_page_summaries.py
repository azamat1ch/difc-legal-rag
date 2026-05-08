#!/usr/bin/env python3
"""Generate retrieval summaries for all pages using Gemini 3 Flash.

Reads page markdown files, sends batches to Gemini, saves summaries to JSON.
Summaries are 300-600 chars, optimized for both FTS keyword search and
semantic embedding similarity.

Usage:
    # Run all pages (5 per batch):
    python scripts/generate_page_summaries.py

    # Specific doc_id:
    python scripts/generate_page_summaries.py --doc-id 03b621728fe2...

    # Custom batch size:
    python scripts/generate_page_summaries.py --batch-size 10

    # Skip already-summarized pages:
    python scripts/generate_page_summaries.py --skip-existing

    # Dry run (list pages, no API calls):
    python scripts/generate_page_summaries.py --dry-run

    # Custom pages/output dirs:
    python scripts/generate_page_summaries.py --pages-dir artifacts/runtime/warmup/pages --output artifacts/runtime/warmup/summaries.json

Requires:
    pip install google-genai
    export GEMINI_API_KEY=your_key_here
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types

MODEL = "gemini-3-flash-preview"

SYSTEM_PROMPT = """\
You are a legal document summarizer for a retrieval system. Your summaries \
power BOTH keyword search (BM25/FTS) and semantic vector search (embeddings).

For each page, write a retrieval summary of 300-600 characters.

## What to include

1. **Document type**: court order, judgment reasons, law article, definitions, \
schedule, enactment clause, recitals, regulatory notice, etc.
2. **Key entities**: party names (claimant, defendant, appellant), judge names, \
company names, tribunal/court name.
3. **Key facts**: monetary amounts (USD, AED), dates, deadlines, percentages, \
interest rates, time periods.
4. **Legal references**: case number (CFI-XXX, CA-XXX, SCT-XXX), article numbers, \
section numbers, law names (e.g. "DIFC Law No. 7 of 2018"), regulation names.
5. **Action/outcome**: ordered, dismissed, allowed, enacted, amended, defined, \
registered, awarded costs, granted permission.
6. **Legal concepts**: jurisdiction, limitation period, fiduciary duty, breach of \
contract, arbitration, security for costs, freezing order, winding up, etc.

## How to write

- Write in natural language — describe what the page says as if answering \
"what is on this page?"
- Use the EXACT terms from the source (don't paraphrase "shall" to "must", \
keep original vocabulary).
- Include specific numbers, names, and dates — these are high-value search terms.
- Don't include boilerplate like "IN THE COURT OF..." or "BETWEEN" headers.
- Don't repeat information — be dense and information-rich.
- Each summary must be self-contained (don't reference other pages).

## Output format

Return a JSON array. Each element has:
- "doc_id": the document ID (from the header)
- "page_number": integer page number (from the header)
- "summary": the 300-600 character summary string

Return ONLY the JSON array, no other text. No markdown fences.
"""


def collect_pages(pages_dir: Path, doc_id: str | None = None) -> list[dict]:
    """Collect all page files with metadata."""
    pages = []
    doc_dirs = sorted(pages_dir.iterdir()) if pages_dir.is_dir() else []

    for d in doc_dirs:
        if not d.is_dir():
            continue
        if doc_id and d.name != doc_id:
            continue
        for page_file in sorted(d.glob("page-*.md")):
            page_num = int(page_file.stem.split("-")[1])
            pages.append({
                "doc_id": d.name,
                "page_number": page_num,
                "path": page_file,
                "text": page_file.read_text(),
            })

    return pages


def build_batch_prompt(batch: list[dict]) -> str:
    """Build the user prompt for a batch of pages."""
    parts = []
    for page in batch:
        parts.append(
            f"=== DOC_ID: {page['doc_id']} | PAGE: {page['page_number']} ===\n\n"
            f"{page['text']}"
        )
    return "\n\n---\n\n".join(parts)


def call_gemini(
    client: genai.Client,
    batch: list[dict],
    max_retries: int = 3,
) -> list[dict]:
    """Call Gemini for one batch, return parsed summaries."""
    prompt = build_batch_prompt(batch)

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)],
        ),
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        thinking_config=types.ThinkingConfig(thinking_level="HIGH"),
        response_mime_type="application/json",
    )

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=config,
            )
            text = response.text.strip()
            # Parse JSON — handle markdown fences if model includes them
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            summaries = json.loads(text)

            # Validate we got the right number
            if len(summaries) != len(batch):
                print(
                    f"  WARNING: expected {len(batch)} summaries, got {len(summaries)}"
                )

            return summaries

        except (json.JSONDecodeError, Exception) as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"  Retry {attempt + 1}/{max_retries} after error: {e}")
                time.sleep(wait)
            else:
                print(f"  FAILED after {max_retries} attempts: {e}")
                # Return empty summaries so we can continue
                return [
                    {
                        "doc_id": p["doc_id"],
                        "page_number": p["page_number"],
                        "summary": "",
                        "error": str(e),
                    }
                    for p in batch
                ]


def main():
    parser = argparse.ArgumentParser(description="Generate page retrieval summaries")
    parser.add_argument(
        "--pages-dir",
        type=Path,
        default=Path("artifacts/runtime/warmup/pages"),
        help="Directory containing doc_id/page-NNN.md files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/runtime/warmup/page_summaries.json"),
        help="Output JSON file path",
    )
    parser.add_argument("--doc-id", type=str, help="Process only this doc_id")
    parser.add_argument(
        "--batch-size", type=int, default=5, help="Pages per API call (default 5)"
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=4,
        help="Max parallel API calls (default 4)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true", help="Skip pages already in output file"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List pages without calling API"
    )
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key and not args.dry_run:
        print("ERROR: Set GEMINI_API_KEY environment variable")
        sys.exit(1)

    # Collect pages
    pages = collect_pages(args.pages_dir, args.doc_id)
    if not pages:
        print(f"No pages found in {args.pages_dir}")
        sys.exit(1)

    # Load existing summaries if skip-existing
    existing: dict[str, dict] = {}
    if args.skip_existing and args.output.exists():
        with open(args.output) as f:
            for s in json.load(f):
                key = f"{s['doc_id']}:{s['page_number']}"
                existing[key] = s

    # Filter out existing
    if existing:
        before = len(pages)
        pages = [
            p
            for p in pages
            if f"{p['doc_id']}:{p['page_number']}" not in existing
        ]
        print(f"Skipping {before - len(pages)} already-summarized pages")

    print(f"Pages to summarize: {len(pages)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Parallel calls: {args.parallel}")
    print(f"Output: {args.output}")
    print()

    if args.dry_run:
        for p in pages:
            print(f"  {p['doc_id'][:12]}... page {p['page_number']} ({len(p['text'])} chars)")
        print(f"\nDry run — {len(pages)} pages, {-(-len(pages)//args.batch_size)} batches")
        return

    # Create batches
    batches = []
    for i in range(0, len(pages), args.batch_size):
        batches.append(pages[i : i + args.batch_size])

    print(f"Total batches: {len(batches)}")
    print()

    client = genai.Client(api_key=api_key)

    all_summaries = list(existing.values())
    completed = 0
    failed = 0

    # Process batches in parallel
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        future_to_batch = {
            executor.submit(call_gemini, client, batch): (i, batch)
            for i, batch in enumerate(batches)
        }

        for future in as_completed(future_to_batch):
            batch_idx, batch = future_to_batch[future]
            try:
                summaries = future.result()
                all_summaries.extend(summaries)
                completed += 1

                # Count errors in this batch
                batch_errors = sum(1 for s in summaries if s.get("error"))
                if batch_errors:
                    failed += batch_errors

                # Progress
                page_ids = [f"p{p['page_number']}" for p in batch]
                doc_short = batch[0]["doc_id"][:8]
                status = "OK" if not batch_errors else f"{batch_errors} errors"
                print(
                    f"  [{completed}/{len(batches)}] {doc_short}... "
                    f"{','.join(page_ids)} — {status}"
                )

                # Save incrementally
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with open(args.output, "w") as f:
                    json.dump(all_summaries, f, indent=2)

            except Exception as e:
                print(f"  BATCH {batch_idx} EXCEPTION: {e}")
                failed += len(batch)

    # Final stats
    valid = sum(1 for s in all_summaries if not s.get("error") and s.get("summary"))
    avg_len = (
        sum(len(s.get("summary", "")) for s in all_summaries if s.get("summary"))
        / max(valid, 1)
    )
    print(f"\nDONE: {valid} summaries, {failed} failed, avg {avg_len:.0f} chars")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()

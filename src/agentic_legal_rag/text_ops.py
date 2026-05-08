"""Shared text helpers used across contract and serialization code."""

from __future__ import annotations

import re
from datetime import datetime


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_iso_date(raw: str) -> str | None:
    raw = normalize_whitespace(raw)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return raw
    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def trim_free_text(text: str, max_chars: int = 280) -> str:
    text = normalize_whitespace(text)
    if len(text) <= max_chars:
        return text
    trimmed = text[: max_chars - 3].rstrip(" ,;:")
    return f"{trimmed}..."


def count_sentences(text: str) -> int:
    parts = [part for part in re.split(r"(?<=[.!?])\s+", normalize_whitespace(text)) if part]
    return len(parts)

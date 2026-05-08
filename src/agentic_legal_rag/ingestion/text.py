"""Shared text normalization utilities.

Used by the normalizer (Pass 1) and retrieval builder to ensure consistent
text processing across the pipeline.
"""

from __future__ import annotations

import re


def normalize_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def markdown_to_plain_text(markdown: str) -> str:
    text = re.sub(r"^#{1,6}\s*", "", markdown, flags=re.MULTILINE)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("`", "")
    text = text.replace("|", " ")
    return _normalize_plain_text(text)


def build_search_text(text: str) -> str:
    flattened = re.sub(r"\s+", " ", _normalize_plain_text(text)).strip()
    replacements = {
        r"\bA\s*RB\b": "ARB",
        r"\bC\s*A\b": "CA",
        r"\bC\s*FI\b": "CFI",
        r"\bD\s*EC\b": "DEC",
        r"\bE\s*NF\b": "ENF",
        r"\bS\s*CT\b": "SCT",
        r"\bT\s*CD\b": "TCD",
    }
    for pattern, replacement in replacements.items():
        flattened = re.sub(pattern, replacement, flattened)
    return re.sub(r"\b(?:[A-Z]\s+){1,}[A-Z]\b", lambda match: match.group(0).replace(" ", ""), flattened)


def _normalize_plain_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    lines = [_normalize_line(line) for line in text.split("\n")]
    cleaned_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
            continue
        blank_streak = 0
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _normalize_line(text: str) -> str:
    compact = re.sub(r"[ \t]+", " ", text).strip()
    if not compact:
        return ""
    compact = re.sub(r"\b(?:A|C|D|E|S|T)\s+(?:RB|A|FI|EC|NF|CT|CD)\b", _normalize_spaced_case_ids, compact)
    compact = re.sub(r"\b(?:[A-Z]\s+){1,}[A-Z]\b", lambda match: match.group(0).replace(" ", ""), compact)
    return compact


def _normalize_spaced_case_ids(match: re.Match[str]) -> str:
    return match.group(0).replace(" ", "")

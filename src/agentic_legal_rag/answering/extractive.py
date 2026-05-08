"""Type coercion utilities for Answer Extractor output.

The Kanon Answer Extractor returns text spans. These functions parse
those spans into the typed values expected by the submission contract.
"""

from __future__ import annotations

import re
from datetime import date

ISO_DATE_PATTERN = re.compile(r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b")
LONG_DATE_PATTERN = re.compile(r"\b([0-9]{1,2}\s+[A-Za-z]+\s+[0-9]{4})\b")
NUMBER_PATTERN = re.compile(r"-?[0-9][0-9,]*(?:\.[0-9]+)?")
MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

# Words/phrases that clearly indicate a boolean value.
_TRUE_SIGNALS = {"yes", "true", "correct", "affirmed", "granted", "allowed", "upheld", "valid"}
_FALSE_SIGNALS = {"no", "false", "incorrect", "denied", "dismissed", "rejected", "refused", "void", "invalid"}


def parse_boolean(text: str) -> bool | None:
    """Parse extractor output into a boolean.

    Checks for explicit yes/no signals first. Falls back to None if ambiguous.
    """
    lowered = text.strip().lower().rstrip(".")
    # Exact match on short responses (extractor often returns just "Yes" or "No")
    if lowered in _TRUE_SIGNALS:
        return True
    if lowered in _FALSE_SIGNALS:
        return False
    # Check if the text starts with a clear signal
    first_word = lowered.split()[0] if lowered else ""
    if first_word in _TRUE_SIGNALS:
        return True
    if first_word in _FALSE_SIGNALS:
        return False
    return None


def extract_best_number(text: str, question_text: str) -> int | float | None:
    """Extract the most relevant number from extractor output."""
    values = []
    for match in NUMBER_PATTERN.finditer(text):
        raw = match.group(0).replace(",", "")
        try:
            values.append(float(raw))
        except ValueError:
            continue
    if not values:
        return None
    question = question_text.lower()
    if any(unit in question for unit in ["days", "months", "years"]):
        return int(values[0])
    return int(values[0]) if values[0].is_integer() else values[0]


def extract_date_value(text: str) -> str | None:
    """Extract a date from extractor output, return ISO format."""
    match = ISO_DATE_PATTERN.search(text)
    if match:
        return match.group(0)
    match = LONG_DATE_PATTERN.search(text)
    if not match:
        return None
    parts = match.group(1).replace(",", "").split()
    if len(parts) != 3:
        return None
    day, month_name, year = parts
    month = MONTHS.get(month_name.lower())
    if month is None:
        return None
    return date(int(year), month, int(day)).isoformat()


def truncate_free_text(text: str) -> str:
    """Normalize whitespace in free-text answer. No hard truncation —
    280 chars is a soft target per organizer clarification; the LLM judge
    evaluates the full text but prefers concise answers."""
    return re.sub(r"\s+", " ", text).strip()

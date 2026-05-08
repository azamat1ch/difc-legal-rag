"""Cerebras LLM generation for answer synthesis.

All questions route through LLM with rich context: markdown evidence,
document metadata labels, and extractor hints when available.

Uses Schema-Guided Reasoning (SGR): the JSON output schema forces the
model to extract verbatim evidence, reason step-by-step, then answer.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time

from cerebras.cloud.sdk import Cerebras
from cerebras.cloud.sdk import APIConnectionError as CerebrasConnectionError
from cerebras.cloud.sdk import InternalServerError as CerebrasInternalError
from cerebras.cloud.sdk import RateLimitError as CerebrasRateLimitError

from agentic_legal_rag.answering.prompts import build_answer_prompt

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "qwen-3-235b-a22b-instruct-2507"
_SENTINEL = object()
_MAX_RETRIES = 4
_RETRY_BACKOFF = (2, 4, 8, 16)  # seconds


def _get_model() -> str:
    return os.environ.get("CEREBRAS_MODEL", _DEFAULT_MODEL)


def cerebras_call_with_retry(client: Cerebras, **kwargs):
    """Call client.chat.completions.create with exponential backoff on 503/429."""
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except (CerebrasInternalError, CerebrasRateLimitError, CerebrasConnectionError) as e:
            if attempt == _MAX_RETRIES:
                raise
            wait = _RETRY_BACKOFF[attempt]
            logger.warning(
                "Cerebras %s (attempt %d/%d) — retrying in %ds",
                type(e).__name__, attempt + 1, _MAX_RETRIES + 1, wait,
            )
            time.sleep(wait)


def _format_evidence(evidence_pages: list[dict]) -> str:
    """Format evidence pages with metadata labels and markdown content.

    If a page dict contains a ``score`` key, include the relevance score
    in the header so the LLM can prioritise higher-confidence pages.
    """
    parts: list[str] = []
    for i, page in enumerate(evidence_pages, 1):
        doc_type = page.get("doc_type") or "document"
        title = page.get("title") or ""
        page_num = page.get("page_number", "?")
        markdown = page.get("markdown", "") or page.get("plain_text", "")
        score = page.get("score")

        total_pages = page.get("total_pages")
        case_number = page.get("case_number")
        if total_pages:
            header = f"[Excerpt {i}: {doc_type}, page {page_num} of {total_pages}"
        else:
            header = f"[Excerpt {i}: {doc_type}, page {page_num}"
        if case_number:
            header += f", {case_number}"
        if title:
            header += f", {title}"
        if score is not None:
            header += f", score={score:.2f}"
        header += "]"

        parts.append(f"{header}\n{markdown}")

    return "\n\n---\n\n".join(parts)


def build_user_prompt(
    question_text: str,
    answer_type: str,
    evidence_pages: list[dict],
    route: str = "",
) -> str:
    """Build a rich user prompt with metadata-labeled evidence."""
    evidence = _format_evidence(evidence_pages)

    prompt_parts = [f"Question: {question_text}"]
    prompt_parts.append(f"\nExpected answer type: {answer_type}")
    if route:
        prompt_parts.append(f"Retrieval route: {route}")
    prompt_parts.append(f"\n{evidence}")

    return "\n".join(prompt_parts)


def _recover_truncated_json(raw: str) -> dict | None:
    """Try to recover a parseable dict from truncated JSON output.

    Strategy:
    1. Try extracting the "answer" field directly via regex.
    2. If that fails (truncation in earlier fields), try closing open
       brackets/braces to make the JSON parseable.
    """
    # Strategy 1: regex for "answer" field
    m = re.search(r'"answer"\s*:\s*("(?:[^"\\]|\\.)*"|\[.*?\]|true|false|null|\d+(?:\.\d+)?)', raw)
    if m:
        try:
            answer = json.loads(m.group(1))
            logger.warning("Recovered answer from truncated JSON: %s", raw[:120])
            return {"answer": answer, "reasoning": "truncated_response"}
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 2: close open brackets/braces to make partial JSON parseable
    # This handles truncation inside relevant_excerpts or reasoning
    stripped = raw.rstrip()
    # Try increasingly aggressive closings
    for suffix in ['"}]}', '"]}', ']}', '"}', '"]', '}', ']']:
        try:
            parsed = json.loads(stripped + suffix)
            if isinstance(parsed, dict):
                logger.warning("Recovered truncated JSON by closing brackets: %s", raw[:120])
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue

    return None


class CerebrasClient:
    """Thin wrapper around the Cerebras SDK for answer generation."""

    def __init__(self, api_key: str | None = None) -> None:
        resolved_key = api_key or os.environ.get("CEREBRAS_API_KEY")
        if not resolved_key:
            raise ValueError(
                "A Cerebras API key is required. Pass api_key= or set CEREBRAS_API_KEY."
            )
        self._client = Cerebras(api_key=resolved_key)
        self._model = _get_model()

    def generate_answer(
        self,
        question_text: str,
        answer_type: str,
        evidence_pages: list[dict],
        route: str = "",
    ) -> dict:
        """Generate an answer from evidence using SGR prompts.

        Returns ``{"answer": ..., "reasoning": "...", "answerable": ..., "used_excerpts": [...]}``
        or ``{"answer": None, "reasoning": "..."}`` on failure.
        """
        if not evidence_pages:
            return {"answer": None, "reasoning": "no_evidence"}

        # Build type + route specific SGR system prompt
        system_prompt = build_answer_prompt(answer_type, route=route)

        user_prompt = build_user_prompt(
            question_text, answer_type, evidence_pages, route=route,
        )

        call_start = time.perf_counter()
        try:
            response = cerebras_call_with_retry(
                self._client,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=self._model,
                stream=False,
                max_completion_tokens=16000,
                #reasoning_effort="high",
                temperature=0,
                response_format={"type": "json_object"},
            )
        except Exception:
            logger.exception("Cerebras API call failed")
            return {"answer": None, "reasoning": "api_error"}

        llm_duration_ms = int((time.perf_counter() - call_start) * 1000)

        # Extract real token counts from API response
        usage = response.usage
        input_tokens = 0
        output_tokens = 0
        reasoning_tokens = 0
        if usage:
            input_tokens = getattr(usage, "prompt_tokens", 0) or 0
            output_tokens = getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "completion_tokens_details", None)
            if details:
                reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0

        raw_content = response.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            parsed = _recover_truncated_json(raw_content)
            if parsed is None:
                logger.warning("Cerebras returned non-JSON: %s", raw_content[:200])
                return {"answer": raw_content.strip(), "reasoning": "non_json_response"}

        # Parse used_excerpts — validate as list of ints
        # Distinguish "field missing" (None) from "explicitly empty" ([])
        raw_excerpts = parsed.get("used_excerpts", _SENTINEL)
        if raw_excerpts is _SENTINEL:
            used_excerpts = None  # LLM didn't return the field
        elif isinstance(raw_excerpts, list):
            used_excerpts = [v for v in raw_excerpts if isinstance(v, int) and v >= 1]
        else:
            used_excerpts = None

        raw_answerable = parsed.get("answerable")
        answerable = raw_answerable if isinstance(raw_answerable, bool) else None

        # Log SGR reasoning fields for debugging
        q_analysis = parsed.get("question_analysis", "")
        e_assessment = parsed.get("evidence_assessment", "")
        if q_analysis:
            logger.debug("SGR question_analysis: %s", q_analysis[:200])
        if e_assessment:
            logger.debug("SGR evidence_assessment: %s", e_assessment[:300])

        return {
            "answer": parsed.get("answer"),
            "reasoning": e_assessment or q_analysis,
            "answerable": answerable,
            "used_excerpts": used_excerpts,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "llm_duration_ms": llm_duration_ms,
        }

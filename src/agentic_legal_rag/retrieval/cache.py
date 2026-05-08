"""SQLite-backed API response cache for iterative retrieval evaluation.

Wraps an IsaacusClient and caches ``embed_query`` and ``rerank`` responses
so repeated eval-retrieval runs avoid redundant API calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..enrichment.client import IsaacusClient

logger = logging.getLogger(__name__)


class CachedIsaacusClient:
    """Caching proxy for IsaacusClient.

    Caches ``embed_query`` and ``rerank`` in a local SQLite DB.
    All other calls are forwarded unchanged.
    """

    def __init__(self, inner: "IsaacusClient", cache_path: Path) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(cache_path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)"
        )
        self._db.commit()
        self.hits = 0
        self.misses = 0

    # ------------------------------------------------------------------
    # Cached methods
    # ------------------------------------------------------------------

    def embed_query(self, text: str, dimensions: int = 1792) -> list[float]:
        key = f"eq:{dimensions}:{self._hash(text)}"
        cached = self._get(key)
        if cached is not None:
            return cached
        result = self._inner.embed_query(text, dimensions)
        self._set(key, result)
        return result

    def rerank(self, query: str, texts: list[str]) -> list[dict]:
        payload = query + "\x00" + "\x00".join(texts)
        key = f"rr:{self._hash(payload)}"
        cached = self._get(key)
        if cached is not None:
            return cached
        result = self._inner.rerank(query, texts)
        self._set(key, result)
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _get(self, key: str):
        with self._lock:
            row = self._db.execute(
                "SELECT value FROM cache WHERE key = ?", (key,)
            ).fetchone()
            if row is not None:
                self.hits += 1
                return json.loads(row[0])
            self.misses += 1
            return None

    def _set(self, key: str, value) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
            self._db.commit()

    def close(self) -> None:
        self._db.close()

    def __getattr__(self, name):
        """Forward everything else to the wrapped client."""
        return getattr(self._inner, name)

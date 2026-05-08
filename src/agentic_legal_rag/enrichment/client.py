from __future__ import annotations

import os

import isaacus


class IsaacusClient:
    """Unified client for all Kanon model interactions.

    Wraps the isaacus Python SDK to centralise auth, model selection,
    timeout, and error handling.
    """

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        """Initialise the client.

        ``api_key`` defaults to the ``ISAACUS_API_KEY`` environment variable.
        """
        resolved_key = api_key or os.environ.get("ISAACUS_API_KEY")
        if not resolved_key:
            raise ValueError(
                "An Isaacus API key is required. Pass api_key= or set ISAACUS_API_KEY."
            )
        self._client = isaacus.Isaacus(
            api_key=resolved_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    # ------------------------------------------------------------------
    # Enrichment
    # ------------------------------------------------------------------

    def enrich(
        self,
        texts: list[str],
        overflow_strategy: str = "auto",
    ) -> list[dict]:
        """Run Kanon 2 Enricher.  Up to 8 texts per call.

        Returns a list of ILGS document dicts (one per input text),
        ordered by their original index.
        """
        response = self._client.enrichments.create(
            model="kanon-2-enricher",
            texts=texts,
            overflow_strategy=overflow_strategy,  # type: ignore[arg-type]
        )
        # Sort by original index and convert pydantic models to dicts
        sorted_results = sorted(response.results, key=lambda r: r.index)
        return [r.document.model_dump() for r in sorted_results]

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(self, query: str, texts: list[str], is_iql: bool = True) -> list[dict]:
        """Run Kanon Universal Classifier.

        Returns per-text dicts with ``index`` and ``score`` keys,
        ordered by original index.
        """
        response = self._client.classifications.universal.create(
            model="kanon-universal-classifier",
            query=query,
            texts=texts,
            is_iql=is_iql,
        )
        sorted_cls = sorted(response.classifications, key=lambda c: c.index)
        return [{"index": c.index, "score": c.score} for c in sorted_cls]

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def embed_documents(
        self,
        texts: list[str],
        dimensions: int = 1792,
    ) -> list[list[float]]:
        """Kanon 2 Embedder for documents."""
        # Map non-empty texts to their original indices
        zero_vec = [0.0] * dimensions
        live = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        if not live:
            return [zero_vec] * len(texts)

        live_indices, live_texts = zip(*live)
        response = self._client.embeddings.create(
            model="kanon-2-embedder",
            texts=list(live_texts),
            task="retrieval/document",
            dimensions=dimensions,
        )
        sorted_embs = sorted(response.embeddings, key=lambda e: e.index)

        result = [zero_vec] * len(texts)
        for idx, emb in zip(live_indices, sorted_embs):
            result[idx] = emb.embedding
        return result

    def embed_query(self, text: str, dimensions: int = 1792) -> list[float]:
        """Kanon 2 Embedder for queries."""
        response = self._client.embeddings.create(
            model="kanon-2-embedder",
            texts=text,
            task="retrieval/query",
            dimensions=dimensions,
        )
        return response.embeddings[0].embedding

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------

    def rerank(self, query: str, texts: list[str]) -> list[dict]:
        """Kanon 2 Reranker.

        Returns list of ``{index, score}`` dicts sorted by descending score.
        """
        response = self._client.rerankings.create(
            model="kanon-2-reranker",
            query=query,
            texts=texts,
        )
        return [{"index": r.index, "score": r.score} for r in response.results]

    # ------------------------------------------------------------------
    # Answer extraction
    # ------------------------------------------------------------------

    def extract_answers(
        self,
        query: str,
        texts: list[str],
        ignore_inextractability: bool = True,
    ) -> list[dict]:
        """Kanon Answer Extractor.

        Returns list of extraction dicts (one per input text), each
        containing ``index``, ``answers``, and ``inextractability_score``.
        """
        response = self._client.extractions.qa.create(
            model="kanon-answer-extractor",
            query=query,
            texts=texts,
            ignore_inextractability=ignore_inextractability,
        )
        return [e.model_dump() for e in response.extractions]

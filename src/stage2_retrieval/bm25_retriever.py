"""
bm25_retriever.py — Stage 2a: Sparse BM25 retrieval over all candidates.

Builds a BM25 index from candidate text documents and queries it with the
JD retrieval query. Returns top-K candidates with normalized BM25 scores.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from src.config import BM25_TOP_K
from src.utils import normalize_text, build_candidate_text


class BM25Retriever:
    """
    Sparse keyword retrieval using BM25Okapi.

    Usage:
        retriever = BM25Retriever()
        retriever.build_index(candidates)
        results = retriever.search(query, top_k=2000)
    """

    def __init__(self) -> None:
        self.bm25: Optional[BM25Okapi] = None
        self.candidate_ids: list[str] = []
        self.tokenized_corpus: list[list[str]] = []

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenizer after normalization."""
        return normalize_text(text).split()

    def build_index(self, candidates: list[dict]) -> None:
        """
        Build BM25 index from candidate records.

        Args:
            candidates: List of raw candidate dicts.
        """
        logger.info(f"Building BM25 index for {len(candidates):,} candidates…")
        start = time.time()

        self.candidate_ids = [c["candidate_id"] for c in candidates]
        self.tokenized_corpus = [
            self._tokenize(build_candidate_text(c)) for c in candidates
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        elapsed = time.time() - start
        logger.info(f"BM25 index built in {elapsed:.1f}s — {len(self.candidate_ids):,} docs")

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[dict]:
        """
        Search the BM25 index.

        Args:
            query: The JD retrieval query string.
            top_k: Number of top candidates to return.

        Returns:
            List of dicts: [{"candidate_id": ..., "bm25_score": float}, ...]
            Scores are normalized to [0, 1].
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call build_index() first.")

        tokenized_query = self._tokenize(query)
        logger.info(f"BM25 query: {' '.join(tokenized_query[:10])}…")

        start = time.time()
        scores = self.bm25.get_scores(tokenized_query)
        elapsed = time.time() - start
        logger.debug(f"BM25 scoring took {elapsed:.2f}s")

        # Normalize scores to [0, 1]
        max_score = scores.max() if scores.max() > 0 else 1.0
        normalized = scores / max_score

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = [
            {
                "candidate_id": self.candidate_ids[i],
                "bm25_score": float(normalized[i]),
                "bm25_rank": rank + 1,
            }
            for rank, i in enumerate(top_indices)
        ]

        logger.info(
            f"BM25 search returned {len(results):,} candidates "
            f"(top score: {results[0]['bm25_score']:.4f})"
        )
        return results

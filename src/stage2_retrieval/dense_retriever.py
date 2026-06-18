"""
dense_retriever.py — Stage 2b: Dense embedding retrieval using FAISS.

Embeds candidates using BAAI/bge-small-en-v1.5, builds a FAISS index,
and retrieves the top-K semantically similar candidates for the JD query.
CPU-only, batched for memory efficiency.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import faiss
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.config import (
    DENSE_TOP_K,
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MAX_LENGTH,
)
from src.utils import build_candidate_text_very_short


class DenseRetriever:
    """
    Dense semantic retrieval using FAISS + sentence-transformers.

    Usage:
        retriever = DenseRetriever()
        retriever.build_index(candidates)
        results = retriever.search(query, top_k=2000)
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        logger.info(f"Loading embedding model: {model_name}")
        start = time.time()
        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = EMBEDDING_MAX_LENGTH
        logger.info(f"Model loaded in {time.time()-start:.1f}s")

        self.index: Optional[faiss.Index] = None
        self.candidate_ids: list[str] = []
        self.embedding_dim: int = self.model.get_sentence_embedding_dimension()

    def _embed_texts(self, texts: list[str], desc: str = "Embedding") -> np.ndarray:
        """Embed a list of texts in batches, return (N, dim) float32 array."""
        embeddings = self.model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,   # L2 normalize → cosine via inner product
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def build_index(self, candidates: list[dict]) -> None:
        """
        Encode all candidates and build a FAISS IndexFlatIP index.

        Args:
            candidates: List of raw candidate dicts.
        """
        logger.info(f"Building dense index for {len(candidates):,} candidates…")
        start = time.time()

        self.candidate_ids = [c["candidate_id"] for c in candidates]
        texts = [build_candidate_text_very_short(c) for c in candidates]

        logger.info("Encoding candidate texts (this is the longest step)…")
        embeddings = self._embed_texts(texts, desc="Candidates")

        # Use IndexFlatIP — exact inner product (= cosine since normalized)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)

        elapsed = time.time() - start
        logger.info(
            f"Dense index built in {elapsed:.1f}s — "
            f"{self.index.ntotal:,} vectors of dim {self.embedding_dim}"
        )

    def search(self, query: str, top_k: int = DENSE_TOP_K) -> list[dict]:
        """
        Search the FAISS index with a query string.

        Args:
            query: JD retrieval query text.
            top_k: Number of top candidates to return.

        Returns:
            List of dicts: [{"candidate_id": ..., "dense_score": float, "dense_rank": int}]
            Scores are already in [0, 1] (cosine similarity of normalized vectors).
        """
        if self.index is None:
            raise RuntimeError("FAISS index not built. Call build_index() first.")

        start = time.time()
        query_embedding = self._embed_texts([query])   # shape (1, dim)

        distances, indices = self.index.search(query_embedding, top_k)
        elapsed = time.time() - start

        distances = distances[0]   # shape (top_k,)
        indices = indices[0]

        # Cosine similarity is already in [-1, 1]; clip to [0, 1]
        scores_clipped = np.clip(distances, 0.0, 1.0)

        results = [
            {
                "candidate_id": self.candidate_ids[idx],
                "dense_score": float(scores_clipped[rank]),
                "dense_rank": rank + 1,
            }
            for rank, idx in enumerate(indices)
            if idx >= 0  # FAISS returns -1 for empty slots
        ]

        logger.info(
            f"Dense search returned {len(results):,} candidates in {elapsed:.2f}s "
            f"(top score: {results[0]['dense_score']:.4f})"
        )
        return results

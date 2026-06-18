"""
fusion.py — Stage 2d: Reciprocal Rank Fusion (RRF) to combine BM25, dense,
and signal-filtered candidate pools into a unified ranked list.
"""

from __future__ import annotations

from loguru import logger

from src.config import RRF_K, RETRIEVAL_FINAL_TOP_K


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    id_key: str = "candidate_id",
    k: int = RRF_K,
) -> list[dict]:
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion.

    RRF score = Σ_method [ 1 / (k + rank_in_method) ]

    Args:
        result_lists: Each element is a ranked list of dicts, each containing
                      `id_key` and a `*_rank` field (1-indexed).
        id_key: The dict key identifying each candidate.
        k: RRF constant (typically 60).

    Returns:
        List of dicts with {"candidate_id": ..., "rrf_score": float},
        sorted by rrf_score descending.
    """
    rrf_scores: dict[str, float] = {}

    for result_list in result_lists:
        for item in result_list:
            cid = item[id_key]
            # Use the rank field if present, else use position in list
            rank = item.get("bm25_rank") or item.get("dense_rank") or item.get("signal_rank", 1)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    fused = [
        {"candidate_id": cid, "rrf_score": score}
        for cid, score in rrf_scores.items()
    ]
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused


def fuse_retrieval_results(
    bm25_results: list[dict],
    dense_results: list[dict],
    signal_results: list[dict],
    candidates_index: dict[str, dict],
    top_k: int = RETRIEVAL_FINAL_TOP_K,
) -> list[dict]:
    """
    Fuse BM25, dense, and signal results into a single ranked pool.

    Args:
        bm25_results: From BM25Retriever.search()
        dense_results: From DenseRetriever.search()
        signal_results: From compute_signal_modifiers() — all candidates
        candidates_index: {candidate_id: full_candidate_dict}
        top_k: Final pool size.

    Returns:
        List of enriched candidate dicts with all retrieval scores attached.
        Each dict contains:
          candidate_id, rrf_score, bm25_score, dense_score, signal_modifier,
          plus the full candidate data nested under "raw_data".
    """
    logger.info(
        f"Fusing: {len(bm25_results):,} BM25 + {len(dense_results):,} dense + "
        f"{len(signal_results):,} signal candidates → top-{top_k}"
    )

    # Build lookup dicts for individual scores
    bm25_lookup: dict[str, dict] = {r["candidate_id"]: r for r in bm25_results}
    dense_lookup: dict[str, dict] = {r["candidate_id"]: r for r in dense_results}
    signal_lookup: dict[str, dict] = {r["candidate_id"]: r for r in signal_results}

    # Run RRF over all three lists
    fused = reciprocal_rank_fusion(
        [bm25_results, dense_results, signal_results],
        k=RRF_K,
    )

    # Take top-K and enrich with all scores + raw data
    enriched: list[dict] = []
    for rrf_rank, item in enumerate(fused[:top_k]):
        cid = item["candidate_id"]
        raw = candidates_index.get(cid, {})

        enriched.append({
            "candidate_id": cid,
            "rrf_score": item["rrf_score"],
            "rrf_rank": rrf_rank + 1,
            "bm25_score": bm25_lookup.get(cid, {}).get("bm25_score", 0.0),
            "dense_score": dense_lookup.get(cid, {}).get("dense_score", 0.0),
            "signal_modifier": signal_lookup.get(cid, {}).get("signal_modifier", 0.5),
            "raw_data": raw,
        })

    logger.info(
        f"Fusion complete: {len(enriched):,} candidates in pool "
        f"(top RRF score: {enriched[0]['rrf_score']:.4f})"
    )
    return enriched

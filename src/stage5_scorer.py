"""
stage5_scorer.py — Final 6-weight scoring formula.

Combines BM25, dense embedding, cross-encoder, behavioral, and feature
engineering scores into a single final_score. Applies penalty/reward
multipliers and normalizes output to [0, 1].
"""

from __future__ import annotations

from loguru import logger

from src.config import SCORING_WEIGHTS, FEATURE_SUBWEIGHTS, TOP_N_OUTPUT
from src.utils import clamp, safe_divide, min_max_normalize


def compute_feature_engineering_score(features: dict) -> float:
    """
    Compute the composite feature engineering score (w5 component).

    Combines: skill_match, production_systems, retrieval, embeddings, career, ranking_eval.
    """
    w = FEATURE_SUBWEIGHTS
    return clamp(
        w["skill_match"] * features.get("skill_match_score", 0.0)
        + w["production_systems_experience"] * features.get("production_systems_experience_score", 0.0)
        + w["retrieval_systems_expertise"] * features.get("retrieval_systems_expertise_score", 0.0)
        + w["embeddings_and_vectors"] * features.get("embeddings_and_vectors_score", 0.0)
        + w["career_trajectory"] * features.get("career_trajectory_score", 0.0)
        + w["ranking_evaluation"] * features.get("ranking_evaluation_score", 0.0)
    )


def compute_final_score(
    candidate_id: str,
    bm25_score: float,
    dense_score: float,
    reranker_score: float,
    behavioral_score: float,
    features: dict,
    penalty_multiplier: float,
    reward_multiplier: float,
    weights: dict | None = None,
) -> float:
    """
    Compute the weighted final score for a single candidate.

    Args:
        weights: Optional override dict for SCORING_WEIGHTS.

    Returns:
        float: Final score in [0, 1].
    """
    w = weights or SCORING_WEIGHTS
    feature_score = compute_feature_engineering_score(features)

    raw = (
        w["bm25"]                * bm25_score
        + w["dense"]             * dense_score
        + w["reranker"]          * reranker_score
        + w["behavioral"]        * behavioral_score
        + w["feature_engineering"] * feature_score
    )

    # Apply penalty (0–1) and reward (1–MAX_REWARD)
    final = clamp(raw * penalty_multiplier * min(reward_multiplier, 1.5))
    return final


def score_candidates(
    reranked_candidates: list[dict],
    feature_matrix: dict[str, dict],
    weights: dict | None = None,
) -> list[dict]:
    """
    Apply the 6-weight formula to all candidates and produce the ranked list.

    Args:
        reranked_candidates: From Stage 4 (has reranker_score, penalty, reward, raw scores).
        feature_matrix: {candidate_id: features_dict} from Stage 3.
        weights: Optional scoring weight override.

    Returns:
        List of scored candidates, sorted by final_score descending.
        Each dict has: candidate_id, final_score, all component scores, features.
    """
    logger.info(f"Computing final scores for {len(reranked_candidates):,} candidates…")

    scored: list[dict] = []

    for candidate in reranked_candidates:
        cid = candidate["candidate_id"]
        features = feature_matrix.get(cid, {})

        final_score = compute_final_score(
            candidate_id=cid,
            bm25_score=candidate.get("bm25_score", 0.0),
            dense_score=candidate.get("dense_score", 0.0),
            reranker_score=candidate.get("reranker_score", 0.0),
            behavioral_score=features.get("behavioral_aggregate_score", 0.0),
            features=features,
            penalty_multiplier=candidate.get("penalty_multiplier", 1.0),
            reward_multiplier=candidate.get("reward_multiplier", 1.0),
            weights=weights,
        )

        scored.append({
            "candidate_id": cid,
            "final_score": final_score,
            "feature_engineering_score": compute_feature_engineering_score(features),
            # Component scores (for Streamlit display)
            "bm25_score": candidate.get("bm25_score", 0.0),
            "dense_score": candidate.get("dense_score", 0.0),
            "reranker_score": candidate.get("reranker_score", 0.0),
            "behavioral_score": features.get("behavioral_aggregate_score", 0.0),
            "penalty_multiplier": candidate.get("penalty_multiplier", 1.0),
            "reward_multiplier": candidate.get("reward_multiplier", 1.0),
            "red_flags": candidate.get("red_flags", []),
            "reward_reasons": candidate.get("reward_reasons", []),
            "features": features,
            "raw_data": candidate.get("raw_data", {}),
        })

    # Sort: score descending, candidate_id ascending for deterministic tie-break
    scored.sort(key=lambda x: (-x["final_score"], x["candidate_id"]))

    # Normalize scores so rank-1 = highest but keep relative differences
    # Use min-max within top-N to spread scores across [0.20, 0.99]
    top_scores = [c["final_score"] for c in scored[:TOP_N_OUTPUT]]
    if top_scores:
        lo, hi = min(top_scores), max(top_scores)
        spread = hi - lo if hi > lo else 1.0
        for c in scored:
            raw = c["final_score"]
            c["normalized_score"] = round(
                0.20 + 0.79 * (raw - lo) / spread, 4
            ) if lo < hi else round(raw, 4)

    # Re-sort using normalized_score to resolve any ties created by 4-decimal rounding
    scored.sort(key=lambda x: (-x.get("normalized_score", x["final_score"]), x["candidate_id"]))

    logger.info(
        f"Scoring complete — "
        f"top: {scored[0]['final_score']:.4f}, "
        f"rank-10: {scored[min(9, len(scored)-1)]['final_score']:.4f}, "
        f"rank-100: {scored[min(99, len(scored)-1)]['final_score']:.4f}"
    )
    return scored

"""
stage4_reranker.py — Cross-encoder reranking + penalty/reward system.

Uses BAAI/bge-reranker-base to compute a semantic relevance score between
the JD and each candidate profile. Applies penalty and reward multipliers
based on career and behavioral signals. Returns top-200 with red flag annotations.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    RERANKER_MODEL,
    RERANKER_TOP_K,
    RERANKER_BATCH_SIZE,
    PENALTIES,
    REWARDS,
    REWARD_THRESHOLDS,
    MAX_REWARD_MULTIPLIER,
    CONSULTING_RATIO_HARD,
    CONSULTING_RATIO_SOFT,
    KEYWORD_STUFFER_MIN_EXPERT_SKILLS,
    INACTIVE_DAYS_THRESHOLD,
    NOTICE_PERIOD_PENALTY_THRESHOLD,
    LOW_RESPONSE_RATE_THRESHOLD,
)
from src.utils import build_candidate_text_short, clamp
from src.stage1_jd_parser import JD_FEATURES


# JD text for cross-encoder input
JD_QUERY_TEXT = (
    "Senior AI/ML Engineer with 5-9 years of experience in production "
    "embeddings-based retrieval systems, vector databases (FAISS, Milvus, "
    "Qdrant, Elasticsearch), hybrid search, and ranking evaluation (NDCG, MRR, MAP). "
    "Strong Python, NLP background. Experience at product companies, not consulting. "
    "Has shipped ranking, search, or recommendation systems to real users. "
    "Strong opinions on retrieval quality and evaluation frameworks."
)


class CrossEncoderReranker:
    """
    Cross-encoder reranker using BAAI/bge-reranker-base.
    """

    def __init__(self, model_name: str = RERANKER_MODEL) -> None:
        logger.info(f"Loading cross-encoder model: {model_name}")
        start = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        logger.info(f"Cross-encoder loaded in {time.time()-start:.1f}s")

    def _score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score a batch of (query, passage) pairs. Returns raw logits."""
        features = self.tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            scores = self.model(**features).logits.squeeze(-1)
        return scores.tolist()

    def rerank(
        self,
        candidates: list[dict],
        top_k: int = RERANKER_TOP_K,
        batch_size: int = RERANKER_BATCH_SIZE,
    ) -> list[dict]:
        """
        Rerank candidates using cross-encoder.

        Args:
            candidates: Enriched candidate dicts from fusion (top-1000).
                        Each has "candidate_id", "raw_data", retrieval scores.
            top_k: How many to return after reranking.
            batch_size: Batch size for inference.

        Returns:
            Top-k candidates with "reranker_score" added, sorted by it.
        """
        logger.info(f"Cross-encoder reranking {len(candidates):,} candidates…")
        start = time.time()

        # Build (query, passage) pairs
        pairs: list[tuple[str, str]] = []
        for c in candidates:
            raw = c.get("raw_data", {})
            passage = build_candidate_text_short(raw)
            pairs.append((JD_QUERY_TEXT, passage))

        # Batch inference
        all_scores: list[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            scores = self._score_batch(batch)
            all_scores.extend(scores if isinstance(scores, list) else [scores])

        elapsed = time.time() - start

        # Normalize scores to [0, 1] using sigmoid
        import math
        def sigmoid(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-x))

        normalized = [sigmoid(s) for s in all_scores]

        # Attach scores
        for candidate, score in zip(candidates, normalized):
            candidate["reranker_score"] = clamp(score)

        # Sort by reranker score and take top-k
        candidates.sort(key=lambda x: x["reranker_score"], reverse=True)
        result = candidates[:top_k]

        logger.info(
            f"Cross-encoder reranking complete in {elapsed:.1f}s — "
            f"top score: {result[0]['reranker_score']:.4f}"
        )
        return result


# =============================================================================
# Penalty / Reward System
# =============================================================================

def compute_penalty_multiplier(features: dict) -> tuple[float, list[str]]:
    """
    Compute multiplicative penalty based on candidate features.

    Returns:
        (multiplier: float, red_flags: list[str])
    """
    multiplier = 1.0
    red_flags: list[str] = []

    # --- Honeypot (immediate zeroing) ---
    if features.get("honeypot_flag", False):
        reasons = features.get("honeypot_reasons", [])
        red_flags.append(f"HONEYPOT: {'; '.join(reasons[:2]) or 'Impossible profile detected'}")
        return 0.0, red_flags

    # --- Consulting ratio ---
    cr = features.get("consulting_ratio", 0.0)
    if cr > CONSULTING_RATIO_HARD:
        multiplier *= PENALTIES["pure_consulting"]
        companies = features.get("consulting_company_names", "consulting firms")
        red_flags.append(f"Pure consulting career ({cr*100:.0f}% of career)")
    elif cr > CONSULTING_RATIO_SOFT:
        multiplier *= PENALTIES["mostly_consulting"]
        red_flags.append(f"Mostly consulting ({cr*100:.0f}% of career)")

    # --- Pure researcher ---
    if features.get("pure_researcher_flag", False):
        multiplier *= PENALTIES["pure_researcher"]
        red_flags.append("Pure researcher background (no production deployment evidence)")

    # --- Keyword stuffer ---
    if features.get("keyword_stuffer_flag", False):
        multiplier *= PENALTIES["keyword_stuffer"]
        red_flags.append("Keyword stuffing detected (many expert skills, minimal endorsements/duration)")

    # --- CV/Speech only ---
    if features.get("cv_speech_only_flag", False):
        multiplier *= PENALTIES["cv_speech_only"]
        red_flags.append("Skills dominated by CV/Speech/Design — no NLP/IR exposure")

    # --- Inactive profile ---
    raw_staleness = features.get("raw_staleness_days", 0)
    if raw_staleness > INACTIVE_DAYS_THRESHOLD:
        multiplier *= PENALTIES["inactive_profile"]
        red_flags.append(f"Profile inactive for {raw_staleness // 30}+ months")

    # --- Very long notice ---
    notice = features.get("raw_notice_days", 30)
    if notice > NOTICE_PERIOD_PENALTY_THRESHOLD:
        multiplier *= PENALTIES["very_long_notice"]
        red_flags.append(f"Notice period {notice}d (threshold: {NOTICE_PERIOD_PENALTY_THRESHOLD}d)")

    # --- Very low response rate ---
    rrr = features.get("raw_response_rate", 0.5)
    if rrr < LOW_RESPONSE_RATE_THRESHOLD:
        multiplier *= PENALTIES["low_response_rate"]
        red_flags.append(f"Recruiter response rate {rrr:.0%} — very low")

    return clamp(multiplier, 0.0, 1.0), red_flags


def compute_reward_multiplier(features: dict) -> tuple[float, list[str]]:
    """
    Compute multiplicative reward based on candidate strengths.

    Returns:
        (multiplier: float [1.0, MAX], reward_reasons: list[str])
    """
    multiplier = 1.0
    rewards_applied: list[str] = []

    # --- Retrieval systems expert ---
    if features.get("retrieval_systems_expertise_score", 0) >= REWARD_THRESHOLDS["retrieval_systems_expert"]:
        multiplier *= REWARDS["retrieval_systems_expert"]
        rewards_applied.append("Strong retrieval systems expertise")

    # --- Embeddings + vectors expert ---
    if features.get("embeddings_and_vectors_score", 0) >= REWARD_THRESHOLDS["embeddings_vectors_expert"]:
        multiplier *= REWARDS["embeddings_vectors_expert"]
        rewards_applied.append("Embeddings and vector DB expertise")

    # --- Evaluation framework expert ---
    if features.get("ranking_evaluation_score", 0) >= REWARD_THRESHOLDS["evaluation_framework_expert"]:
        multiplier *= REWARDS["evaluation_framework_expert"]
        rewards_applied.append("Ranking/evaluation framework knowledge")

    # --- Product company ML experience ---
    cr = features.get("consulting_ratio", 1.0)
    ml_months = features.get("production_ml_months", 0)
    if cr < 0.2 and ml_months >= 36:   # 3+ years ML at product companies
        multiplier *= REWARDS["product_company_ml"]
        rewards_applied.append(f"Strong product company ML background ({ml_months // 12}yr)")

    # --- Active GitHub ---
    github = features.get("raw_github_score", -1)
    if github >= REWARD_THRESHOLDS["active_github"]:
        multiplier *= REWARDS["active_github"]
        rewards_applied.append(f"Active GitHub ({github:.0f}/100)")

    # --- High recruiter responsiveness ---
    rrr = features.get("raw_response_rate", 0)
    if rrr >= REWARD_THRESHOLDS["high_response_rate"]:
        multiplier *= REWARDS["high_response_rate"]
        rewards_applied.append(f"High recruiter responsiveness ({rrr:.0%})")

    # --- Open + fast availability ---
    otw = features.get("raw_open_to_work", False)
    notice = features.get("raw_notice_days", 60)
    if otw and notice <= 30:
        multiplier *= REWARDS["open_and_fast"]
        rewards_applied.append(f"Open to work + {notice}d notice")

    # Cap rewards
    multiplier = min(multiplier, MAX_REWARD_MULTIPLIER)
    return multiplier, rewards_applied


def apply_penalties_rewards(
    candidates: list[dict],
    feature_matrix: dict[str, dict],
) -> list[dict]:
    """
    Apply penalty and reward multipliers to each candidate's reranker score.

    Args:
        candidates: Top-K candidates from cross-encoder reranking.
                    Each has: candidate_id, reranker_score, raw_data, ...
        feature_matrix: {candidate_id: features_dict} from Stage 3.

    Returns:
        Same list with "penalty_multiplier", "reward_multiplier",
        "adjusted_score", "red_flags", "reward_reasons" added.
    """
    logger.info(f"Applying penalties/rewards to {len(candidates):,} candidates…")

    for candidate in candidates:
        cid = candidate["candidate_id"]
        features = feature_matrix.get(cid, {})

        penalty, red_flags = compute_penalty_multiplier(features)
        reward, reward_reasons = compute_reward_multiplier(features)

        adjusted = clamp(candidate.get("reranker_score", 0.5) * penalty * reward)

        candidate["penalty_multiplier"] = penalty
        candidate["reward_multiplier"] = reward
        candidate["adjusted_reranker_score"] = adjusted
        candidate["red_flags"] = red_flags
        candidate["reward_reasons"] = reward_reasons

    return candidates

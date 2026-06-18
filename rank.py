"""
rank.py — Main orchestration entry point.

Run:
    python rank.py --candidates ./candidates.jsonl.gz --out ./submission.csv

Stages:
    1. JD Understanding   (~5s)
    2. Hybrid Retrieval   (~3 min: BM25 + FAISS dense + signal filter + RRF)
    3. Feature Engineering (~30s for top-1000)
    4. Cross-Encoder Reranking (~60s for top-200)
    5. Final Scoring + Reasoning + CSV output + Validation (~15s)
    Total: ~4.5–5 min on CPU within 16 GB RAM
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from loguru import logger

# ── Local imports ──────────────────────────────────────────────────────────────
from src.utils import setup_logger
from src.config import (
    BM25_TOP_K,
    DENSE_TOP_K,
    RETRIEVAL_FINAL_TOP_K,
    RERANKER_TOP_K,
    TOP_N_OUTPUT,
    SCORING_WEIGHTS,
)
from src.data_loader import load_all_candidates, index_candidates_by_id

# Stage 1
from src.stage1_jd_parser import parse_jd, get_retrieval_query

# Stage 2
from src.stage2_retrieval.bm25_retriever import BM25Retriever
from src.stage2_retrieval.dense_retriever import DenseRetriever
from src.stage2_retrieval.signal_filter import compute_signal_modifiers
from src.stage2_retrieval.fusion import fuse_retrieval_results

# Stage 3
from src.stage3_features.profile_features import extract_profile_features
from src.stage3_features.career_features import extract_career_features
from src.stage3_features.behavioral_features import extract_behavioral_features
from src.stage3_features.derived_features import extract_derived_features
from src.stage3_features.honeypot_detector import detect_honeypots
from src.stage3_features.feature_validator import validate_and_impute, validate_feature_matrix

# Stage 4
from src.stage4_reranker import CrossEncoderReranker, apply_penalties_rewards

# Stage 5
from src.stage5_scorer import score_candidates
from src.stage5_reasoning import generate_all_reasonings
from src.stage5_output import (
    write_submission_csv,
    validate_output,
    log_conflicting_signals,
    check_honeypot_rate,
)


# =============================================================================
# Argument Parser
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Redrob Intelligent Candidate Ranking System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--candidates",
        type=str,
        default="./[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl",
        help="Path to candidates.jsonl or candidates.jsonl.gz",
    )
    p.add_argument(
        "--out",
        type=str,
        default="./submission.csv",
        help="Output CSV path",
    )
    p.add_argument(
        "--skip-reranker",
        action="store_true",
        help="Skip Stage 4 cross-encoder (faster, uses feature score only)",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=RETRIEVAL_FINAL_TOP_K,
        help="Size of retrieval pool (reduce for faster runs)",
    )
    p.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Override scoring weights as comma-separated floats: bm25,dense,reranker,behavioral,features",
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    p.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Limit candidates loaded (for testing; use None for full 100K run)",
    )
    return p


def parse_weights(weights_str: str | None) -> dict | None:
    """Parse --weights comma-separated string into a dict."""
    if not weights_str:
        return None
    try:
        vals = [float(v) for v in weights_str.split(",")]
        keys = ["bm25", "dense", "reranker", "behavioral", "feature_engineering"]
        if len(vals) != len(keys):
            logger.warning(f"Expected {len(keys)} weights, got {len(vals)} — using defaults")
            return None
        w = dict(zip(keys, vals))
        total = sum(w.values())
        # Normalize to sum to 1.0
        return {k: v / total for k, v in w.items()}
    except ValueError:
        logger.warning("Could not parse --weights — using defaults")
        return None


# =============================================================================
# Pipeline Orchestrator
# =============================================================================

def run_pipeline(args: argparse.Namespace) -> None:
    pipeline_start = time.time()
    logger.info("=" * 60)
    logger.info("Redrob Intelligent Candidate Ranking Pipeline")
    logger.info("=" * 60)

    weights = parse_weights(args.weights)
    if weights:
        logger.info(f"Custom weights: {weights}")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 1: JD Understanding
    # ─────────────────────────────────────────────────────────────────────────
    t1 = time.time()
    logger.info("[Stage 1] JD Understanding")
    jd_features = parse_jd(output_path="jd_features.json")
    query = get_retrieval_query(jd_features)
    logger.info(f"Stage 1 done in {time.time()-t1:.1f}s")

    # ─────────────────────────────────────────────────────────────────────────
    # Load candidates
    # ─────────────────────────────────────────────────────────────────────────
    t_load = time.time()
    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        # Try alternate paths
        alternates = [
            Path("[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl"),
            Path("[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl.gz"),
            Path("candidates.jsonl"),
            Path("candidates.jsonl.gz"),
        ]
        for alt in alternates:
            if alt.exists():
                candidates_path = alt
                break
        else:
            logger.error(f"Candidates file not found: {args.candidates}")
            sys.exit(1)

    candidates = load_all_candidates(candidates_path, max_candidates=args.max_candidates)
    candidates_index = index_candidates_by_id(candidates)
    valid_ids = set(candidates_index.keys())
    logger.info(f"Loaded {len(candidates):,} candidates in {time.time()-t_load:.1f}s")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2: Hybrid Retrieval
    # ─────────────────────────────────────────────────────────────────────────
    t2 = time.time()
    logger.info("[Stage 2] Hybrid Retrieval")

    # 2a. BM25
    bm25 = BM25Retriever()
    bm25.build_index(candidates)
    bm25_results = bm25.search(query, top_k=BM25_TOP_K)

    # 2b. Dense FAISS
    # To speed up CPU embedding, pre-filter to candidates with some keyword relevance (top 10,000 from BM25)
    logger.info("Pre-filtering candidates for dense retrieval using BM25 pool…")
    bm25_for_dense = bm25.search(query, top_k=min(10000, len(candidates)))
    dense_candidate_ids = {r["candidate_id"] for r in bm25_for_dense}
    dense_candidates = [c for c in candidates if c["candidate_id"] in dense_candidate_ids]

    dense = DenseRetriever()
    dense.build_index(dense_candidates)
    dense_results = dense.search(query, top_k=DENSE_TOP_K)

    # 2c. Signal filter (runs on all candidates)
    signal_results = compute_signal_modifiers(candidates)

    # 2d. RRF Fusion → top-K pool
    top_k = args.top_k
    candidate_pool = fuse_retrieval_results(
        bm25_results, dense_results, signal_results,
        candidates_index=candidates_index,
        top_k=top_k,
    )
    logger.info(f"Stage 2 done in {time.time()-t2:.1f}s — pool size: {len(candidate_pool):,}")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 3: Feature Engineering
    # ─────────────────────────────────────────────────────────────────────────
    t3 = time.time()
    logger.info("[Stage 3] Feature Engineering")

    # Run honeypot detection on pool candidates
    pool_candidates = [c["raw_data"] for c in candidate_pool if c.get("raw_data")]
    honeypot_results = detect_honeypots(pool_candidates)

    # Extract features for each candidate in pool
    feature_matrix: dict[str, dict] = {}
    for c in candidate_pool:
        cid = c["candidate_id"]
        raw = c.get("raw_data", {})
        if not raw:
            continue

        # Combine all feature groups
        profile_feats = extract_profile_features(raw)
        career_feats = extract_career_features(raw)
        behavioral_feats = extract_behavioral_features(raw)
        derived_feats = extract_derived_features(raw)
        hp = honeypot_results.get(cid, {})

        combined = {
            **profile_feats,
            **career_feats,
            **behavioral_feats,
            **derived_feats,
            "honeypot_flag": hp.get("is_honeypot", False),
            "honeypot_confidence": hp.get("confidence", 0.0),
            "honeypot_reasons": hp.get("reasons", []),
        }

        # Validate + impute
        combined = validate_and_impute(combined, candidate_id=cid)
        feature_matrix[cid] = combined

    stats = validate_feature_matrix(list(feature_matrix.values()))
    logger.info(f"Stage 3 done in {time.time()-t3:.1f}s — features for {len(feature_matrix):,} candidates")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 4: Cross-Encoder Reranking + Penalties/Rewards
    # ─────────────────────────────────────────────────────────────────────────
    t4 = time.time()
    logger.info("[Stage 4] Cross-Encoder Reranking")

    if args.skip_reranker:
        logger.info("  (--skip-reranker: using dense scores as reranker proxy)")
        for c in candidate_pool:
            c["reranker_score"] = c.get("dense_score", 0.5)
        reranked = candidate_pool[:RERANKER_TOP_K]
    else:
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank(candidate_pool, top_k=RERANKER_TOP_K)

    reranked = apply_penalties_rewards(reranked, feature_matrix)
    logger.info(f"Stage 4 done in {time.time()-t4:.1f}s — reranked {len(reranked):,} candidates")

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 5: Final Scoring + Reasoning + Output
    # ─────────────────────────────────────────────────────────────────────────
    t5 = time.time()
    logger.info("[Stage 5] Final Scoring + Reasoning + Output")

    # Score
    scored = score_candidates(reranked, feature_matrix, weights=weights)
    
    # Tie-break: sort by normalized_score desc, then by candidate_id asc for deterministic results
    scored.sort(key=lambda x: (-x.get("normalized_score", x.get("final_score", 0.0)), x.get("candidate_id", "")))

    # Generate reasoning
    scored = generate_all_reasonings(scored[:TOP_N_OUTPUT])

    # Save detailed scores for Streamlit dashboard
    scored_json_path = Path(args.out).parent / "scored_candidates.json"
    with open(scored_json_path, "w", encoding="utf-8") as f:
        # Strip raw_data from JSON to keep file size manageable; Streamlit uses features + scores
        json.dump(
            [{k: v for k, v in c.items() if k != "raw_data"} for c in scored],
            f, indent=None, ensure_ascii=False,
        )
    logger.info(f"Detailed scores saved: {scored_json_path}")

    # Write CSV
    output_path = write_submission_csv(scored, args.out, valid_candidate_ids=valid_ids)

    # Validate output
    is_valid = validate_output(output_path, valid_candidate_ids=valid_ids)

    # Honeypot check
    hp_rate = check_honeypot_rate(scored)

    # Log conflicting signals
    log_conflicting_signals(scored)

    logger.info(f"Stage 5 done in {time.time()-t5:.1f}s")

    # ─────────────────────────────────────────────────────────────────────────
    # Summary
    # ─────────────────────────────────────────────────────────────────────────
    total_elapsed = time.time() - pipeline_start
    logger.info("=" * 60)
    logger.info(f"Pipeline complete in {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info(f"Output: {output_path}")
    logger.info(f"Valid: {is_valid}")
    logger.info(f"Honeypot rate in top-100: {hp_rate:.1%}")

    if not is_valid:
        logger.error("Submission FAILED validation. Fix errors above before submitting.")
        sys.exit(1)

    logger.info("✓ Ready to submit!")


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    setup_logger(args.log_level)
    run_pipeline(args)

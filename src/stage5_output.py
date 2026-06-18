"""
stage5_output.py — CSV generator + submission validation pipeline.

Produces the final submission.csv with exactly 100 rows, ranks 1-100,
non-increasing scores, and non-empty reasonings. Runs the official
validate_submission.py checks internally.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

from src.config import TOP_N_OUTPUT


REQUIRED_HEADER = ["candidate_id", "rank", "score", "reasoning"]
CANDIDATE_ID_PATTERN = re.compile(r"^CAND_[0-9]{7}$")


# =============================================================================
# CSV Writer
# =============================================================================

def write_submission_csv(
    scored_candidates: list[dict],
    output_path: str | Path,
    valid_candidate_ids: set[str] | None = None,
) -> Path:
    """
    Write the final submission CSV from scored + reasoned candidates.

    Args:
        scored_candidates: Sorted list of dicts with rank, normalized_score, reasoning.
        output_path: Path to write the CSV file.
        valid_candidate_ids: Set of all valid IDs in candidates.jsonl (for validation).

    Returns:
        Path to the written CSV.
    """
    output_path = Path(output_path)
    top_100 = scored_candidates[:TOP_N_OUTPUT]

    if len(top_100) < TOP_N_OUTPUT:
        logger.warning(
            f"Only {len(top_100)} candidates available — need {TOP_N_OUTPUT}. "
            f"Submission will be invalid."
        )

    rows: list[dict] = []
    seen_ids: set[str] = set()
    seen_scores: list[float] = []

    for rank, candidate in enumerate(top_100, start=1):
        cid = candidate["candidate_id"]
        score = candidate.get("normalized_score", candidate.get("final_score", 0.0))
        reasoning = candidate.get("reasoning", "").strip()

        # Safety: ensure reasoning is never empty
        if not reasoning:
            profile = candidate.get("raw_data", {}).get("profile", {})
            title = profile.get("current_title", "Candidate")
            yoe = profile.get("years_of_experience", 0)
            reasoning = f"{title} with {yoe:.1f}yr experience; ranked by fit signals."

        # Truncate extremely long reasonings (CSV cells)
        if len(reasoning) > 500:
            reasoning = reasoning[:497] + "..."

        seen_ids.add(cid)
        seen_scores.append(score)
        rows.append({
            "candidate_id": cid,
            "rank": rank,
            "score": f"{score:.4f}",
            "reasoning": reasoning,
        })

    # Write CSV
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_HEADER)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Submission CSV written: {output_path} ({len(rows)} rows)")
    return output_path


# =============================================================================
# Validation Pipeline
# =============================================================================

def validate_output(csv_path: str | Path, valid_candidate_ids: set[str] | None = None) -> bool:
    """
    Run internal validation checks matching the official validate_submission.py rules.

    Args:
        csv_path: Path to the submission CSV.
        valid_candidate_ids: If provided, verify all IDs exist in the candidate pool.

    Returns:
        True if all checks pass, False otherwise.
    """
    csv_path = Path(csv_path)
    errors: list[str] = []

    try:
        df = pd.read_csv(csv_path, dtype={"candidate_id": str, "rank": int,
                                           "score": float, "reasoning": str})
    except Exception as e:
        logger.error(f"Cannot read CSV: {e}")
        return False

    # Check 1: Exactly 100 rows
    if len(df) != TOP_N_OUTPUT:
        errors.append(f"Expected {TOP_N_OUTPUT} rows, got {len(df)}")

    # Check 2: Required columns
    if list(df.columns) != REQUIRED_HEADER:
        errors.append(f"Wrong columns: {list(df.columns)} — expected {REQUIRED_HEADER}")

    # Check 3: Ranks 1–100, each exactly once
    expected_ranks = set(range(1, TOP_N_OUTPUT + 1))
    actual_ranks = set(df["rank"].tolist())
    if actual_ranks != expected_ranks:
        missing = expected_ranks - actual_ranks
        dups = df[df["rank"].duplicated()]["rank"].tolist()
        if missing:
            errors.append(f"Missing ranks: {sorted(missing)[:10]}")
        if dups:
            errors.append(f"Duplicate ranks: {dups[:5]}")

    # Check 4: Candidate IDs — valid format
    invalid_ids = df[~df["candidate_id"].str.match(r"^CAND_[0-9]{7}$")]["candidate_id"].tolist()
    if invalid_ids:
        errors.append(f"Invalid candidate_id format: {invalid_ids[:5]}")

    # Check 5: No duplicate candidate IDs
    dup_ids = df[df["candidate_id"].duplicated()]["candidate_id"].tolist()
    if dup_ids:
        errors.append(f"Duplicate candidate_ids: {dup_ids[:5]}")

    # Check 6: Scores non-increasing by rank
    df_sorted = df.sort_values("rank")
    score_violations = []
    for i in range(len(df_sorted) - 1):
        r1, s1 = df_sorted.iloc[i]["rank"], df_sorted.iloc[i]["score"]
        r2, s2 = df_sorted.iloc[i + 1]["rank"], df_sorted.iloc[i + 1]["score"]
        if s1 < s2:
            score_violations.append(f"rank {r1} ({s1:.4f}) < rank {r2} ({s2:.4f})")
    if score_violations:
        errors.append(f"Score not non-increasing: {score_violations[:3]}")

    # Check 7: Equal-score tie-break (candidate_id ascending)
    for i in range(len(df_sorted) - 1):
        r1, s1, c1 = df_sorted.iloc[i]["rank"], df_sorted.iloc[i]["score"], df_sorted.iloc[i]["candidate_id"]
        r2, s2, c2 = df_sorted.iloc[i + 1]["rank"], df_sorted.iloc[i + 1]["score"], df_sorted.iloc[i + 1]["candidate_id"]
        if s1 == s2 and c1 > c2:
            errors.append(f"Tie-break violation at ranks {r1},{r2}: {c1} > {c2}")

    # Check 8: Reasoning non-empty
    empty_reasoning = df[df["reasoning"].isna() | (df["reasoning"].str.strip() == "")]["rank"].tolist()
    if empty_reasoning:
        errors.append(f"Empty reasoning at ranks: {empty_reasoning[:5]}")

    # Check 9: IDs exist in candidate pool (optional)
    if valid_candidate_ids:
        unknown_ids = df[~df["candidate_id"].isin(valid_candidate_ids)]["candidate_id"].tolist()
        if unknown_ids:
            errors.append(f"candidate_ids not in pool: {unknown_ids[:5]}")

    # Report
    if errors:
        logger.error(f"Validation FAILED ({len(errors)} issues):")
        for e in errors:
            logger.error(f"  - {e}")
        return False

    logger.info("[PASS] Submission validation PASSED — all checks OK")
    return True


def log_conflicting_signals(scored_candidates: list[dict], top_n: int = 100) -> None:
    """
    Log candidates in top-N that have conflicting signals (e.g., high score but red flags).
    """
    logger.info("Checking for conflicting signals in top-100…")
    conflicts = 0
    for candidate in scored_candidates[:top_n]:
        rank = candidate.get("rank", 0)
        red_flags = candidate.get("red_flags", [])
        final_score = candidate.get("final_score", 0)

        # High rank but has red flags
        if rank <= 20 and red_flags:
            logger.warning(
                f"Rank {rank} ({candidate['candidate_id']}): "
                f"red flags present — {red_flags[0]}"
            )
            conflicts += 1

        # Low score but top rank (shouldn't happen after normalization)
        if rank <= 10 and final_score < 0.30:
            logger.warning(
                f"Rank {rank} ({candidate['candidate_id']}): "
                f"low raw score {final_score:.3f} in top-10"
            )
            conflicts += 1

    logger.info(f"Conflicting signal check: {conflicts} candidates flagged")


def check_honeypot_rate(scored_candidates: list[dict], top_n: int = 100) -> float:
    """
    Compute the honeypot rate in the top-N. If >10%, warn loudly.

    Returns:
        float: honeypot rate in top-N (0.0–1.0).
    """
    top = scored_candidates[:top_n]
    honeypot_count = sum(
        1 for c in top
        if c.get("features", {}).get("honeypot_flag", False)
    )
    rate = honeypot_count / len(top) if top else 0.0

    if rate > 0.10:
        logger.error(
            f"CRITICAL: Honeypot rate {rate:.1%} in top-{top_n} EXCEEDS 10% threshold! "
            f"Submission will be DISQUALIFIED at Stage 3."
        )
    elif rate > 0.05:
        logger.warning(f"Honeypot rate {rate:.1%} in top-{top_n} — approaching danger zone")
    else:
        logger.info(f"[OK] Honeypot rate {rate:.1%} in top-{top_n} — safe")

    return rate

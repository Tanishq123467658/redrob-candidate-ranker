"""
signal_filter.py — Stage 2c: Behavioral signal scoring for all candidates.

Produces a signal_modifier float [0, 1] per candidate based on platform
engagement signals from redrob_signals. Does NOT hard-exclude candidates
(that's the penalty system's job); just produces a score used in fusion.
"""

from __future__ import annotations

from loguru import logger

from src.config import (
    INACTIVE_DAYS_THRESHOLD,
    NOTICE_PERIOD_SOFT_THRESHOLD,
    NOTICE_PERIOD_PENALTY_THRESHOLD,
    LOW_RESPONSE_RATE_THRESHOLD,
    REFERENCE_DATE,
)
from src.utils import days_since, clamp


def compute_signal_modifier(candidate: dict) -> float:
    """
    Compute a behavioral signal modifier in [0, 1] for a single candidate.

    A score of 1.0 means ideal behavioral signals (active, responsive, available).
    A score of 0.0 would mean completely unavailable / unresponsive.

    Args:
        candidate: Raw candidate dict.

    Returns:
        float: Signal modifier in [0, 1].
    """
    signals = candidate.get("redrob_signals", {})
    score = 0.0
    total_weight = 0.0

    def add(value: float, weight: float) -> None:
        nonlocal score, total_weight
        score += value * weight
        total_weight += weight

    # --- Availability signals ---
    open_to_work = signals.get("open_to_work_flag", False)
    add(1.0 if open_to_work else 0.4, weight=1.5)

    # --- Recency / Activity ---
    last_active = signals.get("last_active_date")
    staleness_days = days_since(last_active, REFERENCE_DATE)
    if staleness_days <= 30:
        activity_score = 1.0
    elif staleness_days <= 90:
        activity_score = 0.85
    elif staleness_days <= 180:
        activity_score = 0.60
    elif staleness_days <= 365:
        activity_score = 0.35
    else:
        activity_score = 0.05   # essentially unavailable
    add(activity_score, weight=1.5)

    # --- Recruiter responsiveness ---
    response_rate = signals.get("recruiter_response_rate", 0.5)
    if response_rate < LOW_RESPONSE_RATE_THRESHOLD:
        rr_score = 0.10
    else:
        rr_score = clamp(response_rate)
    add(rr_score, weight=2.0)

    # --- Notice period ---
    notice = signals.get("notice_period_days", 60)
    if notice <= NOTICE_PERIOD_SOFT_THRESHOLD:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.75
    elif notice <= NOTICE_PERIOD_PENALTY_THRESHOLD:
        notice_score = 0.50
    else:
        notice_score = 0.25
    add(notice_score, weight=1.0)

    # --- Profile completeness ---
    completeness = signals.get("profile_completeness_score", 50) / 100.0
    add(clamp(completeness), weight=0.5)

    # --- Interview completion rate ---
    icr = signals.get("interview_completion_rate", 0.5)
    add(clamp(icr), weight=0.75)

    # Normalize
    raw_score = score / total_weight if total_weight > 0 else 0.5
    return clamp(raw_score)


def compute_signal_modifiers(candidates: list[dict]) -> list[dict]:
    """
    Compute signal modifiers for all candidates.

    Args:
        candidates: List of raw candidate dicts.

    Returns:
        List of dicts: [{"candidate_id": ..., "signal_modifier": float, "signal_rank": int}]
    """
    logger.info(f"Computing signal modifiers for {len(candidates):,} candidates…")

    results = []
    for c in candidates:
        modifier = compute_signal_modifier(c)
        results.append({
            "candidate_id": c["candidate_id"],
            "signal_modifier": modifier,
        })

    # Rank by modifier
    results.sort(key=lambda x: x["signal_modifier"], reverse=True)
    for rank, r in enumerate(results):
        r["signal_rank"] = rank + 1

    logger.info(
        f"Signal modifiers computed — "
        f"top: {results[0]['signal_modifier']:.4f}, "
        f"median: {results[len(results)//2]['signal_modifier']:.4f}, "
        f"bottom: {results[-1]['signal_modifier']:.4f}"
    )
    return results

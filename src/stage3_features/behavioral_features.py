"""
behavioral_features.py — Stage 3c: Normalize all 23 redrob_signals into
a behavioral aggregate score in [0, 1].
"""

from __future__ import annotations

from loguru import logger

from src.config import (
    BEHAVIORAL_SUBWEIGHTS,
    NOTICE_PERIOD_SOFT_THRESHOLD,
    NOTICE_PERIOD_PENALTY_THRESHOLD,
    INACTIVE_DAYS_THRESHOLD,
    LOW_RESPONSE_RATE_THRESHOLD,
    REFERENCE_DATE,
)
from src.utils import clamp, days_since


def extract_behavioral_features(candidate: dict) -> dict:
    """
    Extract and normalize behavioral signals for a single candidate.

    Returns dict with:
        All individual normalized signal scores + behavioral_aggregate_score.
    """
    signals = candidate.get("redrob_signals", {})
    w = BEHAVIORAL_SUBWEIGHTS

    # -------------------------------------------------------------------------
    # 1. recruiter_response_rate [0,1]
    # -------------------------------------------------------------------------
    rrr = signals.get("recruiter_response_rate", 0.3)
    if rrr < LOW_RESPONSE_RATE_THRESHOLD:
        rrr_score = 0.05   # near-disqualifier level
    else:
        rrr_score = clamp(rrr)

    # -------------------------------------------------------------------------
    # 2. open_to_work [0,1] — binary but impactful
    # -------------------------------------------------------------------------
    otw = signals.get("open_to_work_flag", False)
    otw_score = 1.0 if otw else 0.40

    # -------------------------------------------------------------------------
    # 3. interview_completion_rate [0,1]
    # -------------------------------------------------------------------------
    icr = signals.get("interview_completion_rate", 0.5)
    icr_score = clamp(icr)

    # -------------------------------------------------------------------------
    # 4. notice_period — converted to [0,1] (lower notice = higher score)
    # -------------------------------------------------------------------------
    notice = signals.get("notice_period_days", 60)
    if notice <= NOTICE_PERIOD_SOFT_THRESHOLD:
        notice_score = 1.00
    elif notice <= 45:
        notice_score = 0.80
    elif notice <= 60:
        notice_score = 0.65
    elif notice <= NOTICE_PERIOD_PENALTY_THRESHOLD:
        notice_score = 0.45
    else:
        notice_score = 0.20

    # -------------------------------------------------------------------------
    # 5. github_activity_score [-1, 100] → [0,1]
    #    -1 = no GitHub linked → assign 0.05 (not zero, absence is not failure)
    # -------------------------------------------------------------------------
    github = signals.get("github_activity_score", -1)
    if github < 0:
        github_score = 0.05
    else:
        github_score = clamp(github / 100.0)

    # -------------------------------------------------------------------------
    # 6. recent_activity — days since last_active_date
    # -------------------------------------------------------------------------
    staleness = days_since(signals.get("last_active_date"), REFERENCE_DATE)
    if staleness <= 14:
        activity_score = 1.00
    elif staleness <= 30:
        activity_score = 0.95
    elif staleness <= 60:
        activity_score = 0.85
    elif staleness <= 90:
        activity_score = 0.70
    elif staleness <= 180:
        activity_score = 0.45
    elif staleness <= 365:
        activity_score = 0.20
    else:
        activity_score = 0.02

    # -------------------------------------------------------------------------
    # 7. profile_completeness [0–100] → [0,1]
    # -------------------------------------------------------------------------
    completeness = signals.get("profile_completeness_score", 50)
    completeness_score = clamp(completeness / 100.0)

    # -------------------------------------------------------------------------
    # 8. Verification bonus: email + phone + linkedin
    # -------------------------------------------------------------------------
    verify_bonus = (
        0.50 * (1.0 if signals.get("verified_email", False) else 0.0)
        + 0.30 * (1.0 if signals.get("verified_phone", False) else 0.0)
        + 0.20 * (1.0 if signals.get("linkedin_connected", False) else 0.0)
    )

    # -------------------------------------------------------------------------
    # Extra signals (used in reasoning but not in main aggregate)
    # -------------------------------------------------------------------------
    avg_response_hours = signals.get("avg_response_time_hours", 48)
    # Fast response: <4h → 1.0; >168h (1 week) → 0.0
    response_speed_score = clamp(1.0 - avg_response_hours / 168.0)

    offer_acceptance = signals.get("offer_acceptance_rate", -1)
    # -1 = no history (neutral); use as 0.5
    offer_score = 0.50 if offer_acceptance < 0 else clamp(offer_acceptance)

    # -------------------------------------------------------------------------
    # Weighted aggregate
    # -------------------------------------------------------------------------
    behavioral_aggregate = (
        w["recruiter_response_rate"]   * rrr_score
        + w["open_to_work"]            * otw_score
        + w["interview_completion_rate"] * icr_score
        + w["notice_period"]           * notice_score
        + w["github_activity"]         * github_score
        + w["recent_activity"]         * activity_score
        + w["profile_completeness"]    * completeness_score
        + w["verification_bonus"]      * verify_bonus
    )

    return {
        # Individual scores
        "recruiter_response_rate_score": rrr_score,
        "open_to_work_score": otw_score,
        "interview_completion_score": icr_score,
        "notice_period_score": notice_score,
        "github_activity_score_norm": github_score,
        "recent_activity_score": activity_score,
        "profile_completeness_score_norm": completeness_score,
        "verification_bonus": verify_bonus,
        "response_speed_score": response_speed_score,
        "offer_acceptance_score": offer_score,

        # Raw values for reasoning
        "raw_response_rate": rrr,
        "raw_notice_days": notice,
        "raw_github_score": github,
        "raw_staleness_days": staleness,
        "raw_open_to_work": otw,
        "raw_interview_rate": icr,
        "raw_completeness": completeness,

        # Final aggregate
        "behavioral_aggregate_score": clamp(behavioral_aggregate),
    }

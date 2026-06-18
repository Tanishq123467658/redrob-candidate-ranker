"""
honeypot_detector.py — Stage 3: Detect candidates with impossible or
self-contradictory profiles (honeypots planted to trap naive ranking systems).

Honeypots are forced to relevance tier 0 in the ground truth.
If >10% of your top-100 are honeypots → DISQUALIFIED.
"""

from __future__ import annotations

from loguru import logger

from src.utils import parse_date, days_since, proficiency_weight
from src.config import REFERENCE_DATE


def detect_honeypot(candidate: dict) -> tuple[bool, float, list[str]]:
    """
    Determine if a candidate is a honeypot profile.

    Returns:
        (is_honeypot: bool, confidence: float, reasons: list[str])
        confidence is in [0, 1]; reasons explain which checks triggered.
    """
    flags: list[str] = []
    confidence_sum = 0.0

    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    signals = candidate.get("redrob_signals", {})

    # --- Check 1: Expert skill with 0 months duration ---
    expert_zero_duration = [
        s["name"] for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    ]
    if expert_zero_duration:
        flags.append(
            f"Expert proficiency with 0 months duration: {', '.join(expert_zero_duration[:3])}"
        )
        confidence_sum += min(0.4 * len(expert_zero_duration), 0.8)

    # --- Check 2: Many expert skills with 0 endorsements ---
    expert_zero_endorsements = [
        s["name"] for s in skills
        if s.get("proficiency") == "expert" and s.get("endorsements", 1) == 0
    ]
    if len(expert_zero_endorsements) >= 5:
        flags.append(
            f"{len(expert_zero_endorsements)} expert skills with 0 endorsements"
        )
        confidence_sum += 0.5

    # --- Check 3: Career duration sum >> stated years of experience ---
    stated_years = profile.get("years_of_experience", 0)
    total_career_months = sum(r.get("duration_months", 0) for r in career)
    # Allow up to 20% overlap (concurrent roles), but more = impossible
    if stated_years > 0 and total_career_months > (stated_years * 12 * 1.3) + 12:
        excess_months = total_career_months - stated_years * 12
        flags.append(
            f"Career months ({total_career_months}) >> stated exp ({stated_years}yr) "
            f"by {excess_months} months"
        )
        confidence_sum += min(0.3 * (excess_months / 12), 0.6)

    # --- Check 4: last_active_date before signup_date ---
    signup = parse_date(signals.get("signup_date"))
    last_active = parse_date(signals.get("last_active_date"))
    if signup and last_active and last_active < signup:
        flags.append(
            f"last_active ({last_active}) before signup ({signup}) — impossible"
        )
        confidence_sum += 0.9

    # --- Check 5: Experience years vs career history earliest date ---
    if career:
        earliest_start = None
        for role in career:
            d = parse_date(role.get("start_date"))
            if d and (earliest_start is None or d < earliest_start):
                earliest_start = d
        if earliest_start:
            max_possible_years = days_since(
                earliest_start.isoformat(), REFERENCE_DATE
            ) / 365.25
            if stated_years > max_possible_years + 2:
                flags.append(
                    f"Stated exp {stated_years}yr but earliest role started "
                    f"{earliest_start} ({max_possible_years:.1f}yr ago)"
                )
                confidence_sum += 0.7

    # --- Check 6: Current role start after a "past" role end ---
    # Sort career by start date and check for impossible overlaps
    dated_roles = []
    for role in career:
        start = parse_date(role.get("start_date"))
        end = parse_date(role.get("end_date")) if not role.get("is_current") else None
        if start:
            dated_roles.append((start, end, role.get("company", "")))

    dated_roles.sort(key=lambda x: x[0])
    for i in range(len(dated_roles) - 1):
        start_a, end_a, company_a = dated_roles[i]
        start_b, end_b, company_b = dated_roles[i + 1]
        # If role A ended before role B started = fine
        # If role A end date is missing (still current) but another "current" role also exists
        if end_a and start_b and end_a < start_b:
            # Gap is fine — no flag
            pass

    # --- Aggregate ---
    is_honeypot = len(flags) >= 1 and confidence_sum >= 0.7
    confidence = min(confidence_sum, 1.0)

    return is_honeypot, confidence, flags


def detect_honeypots(candidates: list[dict]) -> dict[str, dict]:
    """
    Run honeypot detection over all candidates.

    Returns:
        Dict: {candidate_id: {"is_honeypot": bool, "confidence": float, "reasons": list}}
    """
    logger.info(f"Running honeypot detection on {len(candidates):,} candidates…")
    results: dict[str, dict] = {}
    honeypot_count = 0

    for c in candidates:
        cid = c["candidate_id"]
        is_hp, conf, reasons = detect_honeypot(c)
        results[cid] = {
            "is_honeypot": is_hp,
            "confidence": conf,
            "reasons": reasons,
        }
        if is_hp:
            honeypot_count += 1

    logger.info(
        f"Honeypot detection complete: "
        f"{honeypot_count}/{len(candidates)} flagged as honeypots "
        f"({honeypot_count/len(candidates)*100:.1f}%)"
    )
    return results

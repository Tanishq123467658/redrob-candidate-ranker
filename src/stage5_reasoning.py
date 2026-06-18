"""
stage5_reasoning.py — Human-readable reasoning generator.

Produces specific, factual 1-2 sentence reasoning per candidate.
References actual profile data. Never hallucinates. Tone varies by rank tier.
"""

from __future__ import annotations

from loguru import logger


def _top_skills(matched: list[str], limit: int = 3) -> str:
    """Format top matched skills as a readable string."""
    if not matched:
        return "no direct skill matches"
    return ", ".join(matched[:limit])


def _career_summary(career: list[dict], limit: int = 2) -> str:
    """Summarize top career roles."""
    if not career:
        return "no career history"
    parts = []
    for role in career[:limit]:
        title = role.get("title", "")
        company = role.get("company", "")
        if title and company:
            parts.append(f"{title} @ {company}")
    return "; ".join(parts) if parts else "career not detailed"


def generate_reasoning(
    candidate_id: str,
    scored_candidate: dict,
    rank: int,
) -> str:
    """
    Generate a 1-2 sentence reasoning string for a single candidate.

    Args:
        candidate_id: CAND_XXXXXXX
        scored_candidate: Dict from Stage 5 scorer with features + raw_data.
        rank: Final rank (1–100).

    Returns:
        Reasoning string (no newlines, ≤200 chars ideally, always factual).
    """
    features = scored_candidate.get("features", {})
    raw = scored_candidate.get("raw_data", {})
    profile = raw.get("profile", {})
    career = raw.get("career_history", [])
    signals = raw.get("redrob_signals", {})
    red_flags = scored_candidate.get("red_flags", [])
    rewards = scored_candidate.get("reward_reasons", [])

    # --- Raw data values ---
    title = profile.get("current_title", "Unknown")
    company = profile.get("current_company", "")
    yoe = profile.get("years_of_experience", 0)
    matched_req = features.get("matched_required", [])
    matched_pref = features.get("matched_preferred", [])
    response_rate = signals.get("recruiter_response_rate", 0)
    github = signals.get("github_activity_score", -1)
    notice = signals.get("notice_period_days", 60)
    open_to_work = signals.get("open_to_work_flag", False)

    prod_score = features.get("production_systems_experience_score", 0)
    retrieval_score = features.get("retrieval_systems_expertise_score", 0)
    embed_score = features.get("embeddings_and_vectors_score", 0)
    rank_eval_score = features.get("ranking_evaluation_score", 0)
    cr = features.get("consulting_ratio", 0)

    parts: list[str] = []

    # =========================================================================
    # POSITIVE SIGNALS (top reasons)
    # =========================================================================

    # Title + experience (always include)
    parts.append(f"{title} with {yoe:.1f}yr exp")

    # Retrieval/embedding specific strengths
    if retrieval_score >= 0.6:
        skills_str = _top_skills(matched_req)
        parts.append(f"retrieval systems expertise ({skills_str})")
    elif embed_score >= 0.6:
        parts.append(f"embeddings/vector DB background")
    elif matched_req:
        parts.append(f"matches {len(matched_req)} required skills ({_top_skills(matched_req, 2)})")

    # Production evidence
    if prod_score >= 0.6:
        recent_role = career[0] if career else {}
        parts.append(
            f"production deployment evidence at {recent_role.get('company', company)}"
        )

    # Evaluation expertise
    if rank_eval_score >= 0.5:
        parts.append("knows ranking evaluation metrics (NDCG/MRR)")

    # Behavioral signals (positive)
    if github >= 50:
        parts.append(f"active GitHub ({github:.0f}/100)")
    if response_rate >= 0.7:
        parts.append(f"high recruiter responsiveness ({response_rate:.0%})")
    if open_to_work and notice <= 30:
        parts.append(f"open to work, {notice}d notice")
    elif open_to_work:
        parts.append("actively looking")

    # =========================================================================
    # CONCERNS / RED FLAGS (always honest)
    # =========================================================================
    if red_flags:
        # Include the first red flag briefly
        flag = red_flags[0]
        # Abbreviate long flags
        if len(flag) > 60:
            flag = flag[:57] + "…"
        parts.append(f"⚠ {flag}")

    # Long notice (if not already in red_flags)
    if notice > 30 and not any("notice" in f.lower() for f in red_flags):
        parts.append(f"notice period {notice}d")

    # Low response (if not already in red_flags)
    if response_rate < 0.20 and not any("response rate" in f.lower() for f in red_flags):
        parts.append(f"low recruiter response rate ({response_rate:.0%})")

    # Consulting background (honest)
    if 0.3 < cr < 0.6 and not any("consulting" in f.lower() for f in red_flags):
        parts.append("some consulting background")

    # =========================================================================
    # Assemble reasoning (rank-tier tone)
    # =========================================================================
    if rank <= 20:
        # Lead with strengths, very brief concern if any
        positive_parts = [p for p in parts if not p.startswith("⚠")][:3]
        concern_parts = [p for p in parts if p.startswith("⚠")][:1]
        all_parts = positive_parts + concern_parts
    elif rank <= 60:
        # Balanced — mix of strengths and gaps
        all_parts = parts[:4]
    else:
        # Bottom tier — honest about limitations
        positive_parts = [p for p in parts if not p.startswith("⚠")][:2]
        concern_parts = [p for p in parts if p.startswith("⚠")][:2]
        all_parts = positive_parts + concern_parts

    reasoning = "; ".join(all_parts) + "."
    # Ensure it's not empty
    if reasoning.strip() in {".", ""}:
        reasoning = f"{title} with {yoe:.1f}yr experience; signals reviewed."

    return reasoning


def generate_all_reasonings(scored_candidates: list[dict]) -> list[dict]:
    """
    Generate reasoning for all top-N candidates.

    Args:
        scored_candidates: Already sorted by final_score, rank assigned.

    Returns:
        Same list with "reasoning" field added.
    """
    logger.info(f"Generating reasoning for {len(scored_candidates):,} candidates…")

    for rank, candidate in enumerate(scored_candidates, start=1):
        cid = candidate["candidate_id"]
        reasoning = generate_reasoning(cid, candidate, rank)
        candidate["reasoning"] = reasoning
        candidate["rank"] = rank

    logger.info("Reasoning generation complete")
    return scored_candidates

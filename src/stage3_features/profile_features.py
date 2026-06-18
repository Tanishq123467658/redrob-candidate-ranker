"""
profile_features.py — Stage 3a: Skills match, education relevance,
certification alignment, and profile completeness scoring.
"""

from __future__ import annotations

import re
from loguru import logger

from src.config import (
    REQUIRED_SKILLS,
    PREFERRED_SKILLS,
    CV_SPEECH_ONLY_SKILLS,
    RETRIEVAL_SKILL_NAMES,
    EMBEDDING_SKILL_NAMES,
    RANKING_EVAL_SKILL_NAMES,
    EDUCATION_TIER_SCORES,
    RELEVANT_FIELDS_OF_STUDY,
    KEYWORD_STUFFER_MIN_EXPERT_SKILLS,
    KEYWORD_STUFFER_MAX_AVG_ENDORSEMENTS,
)
from src.utils import (
    normalize_skill_name,
    proficiency_weight,
    clamp,
    safe_divide,
    text_contains_any,
)


# =============================================================================
# Skill Matching
# =============================================================================

REQUIRED_SKILL_SET = {normalize_skill_name(s) for s in REQUIRED_SKILLS}
PREFERRED_SKILL_SET = {normalize_skill_name(s) for s in PREFERRED_SKILLS}
CV_SPEECH_SET = {normalize_skill_name(s) for s in CV_SPEECH_ONLY_SKILLS}
RETRIEVAL_SET = {normalize_skill_name(s) for s in RETRIEVAL_SKILL_NAMES}
EMBEDDING_SET = {normalize_skill_name(s) for s in EMBEDDING_SKILL_NAMES}
RANKING_SET = {normalize_skill_name(s) for s in RANKING_EVAL_SKILL_NAMES}


def _skill_matches(skill_name: str, target_set: set[str]) -> bool:
    """True if normalized skill name matches or overlaps with target set."""
    norm = normalize_skill_name(skill_name)
    if norm in target_set:
        return True
    # Substring match (bidirectional)
    for t in target_set:
        if t in norm or norm in t:
            return True
    return False


def compute_skill_match_score(skills: list[dict]) -> dict[str, float]:
    """
    Compute skill-based scores for a candidate.

    Returns:
        dict with keys:
          required_match_score: [0,1] coverage of required skills, weighted by proficiency+trust
          preferred_match_score: [0,1] coverage of preferred skills
          keyword_stuffer_flag: bool — detected as keyword stuffer
          cv_speech_only_flag: bool — skills are dominated by CV/speech/design
          matched_required: list of matched required skill names
          matched_preferred: list of matched preferred skill names
    """
    if not skills:
        return {
            "required_match_score": 0.0,
            "preferred_match_score": 0.0,
            "keyword_stuffer_flag": False,
            "cv_speech_only_flag": False,
            "matched_required": [],
            "matched_preferred": [],
        }

    # --- Keyword stuffing detection ---
    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    if len(expert_skills) >= KEYWORD_STUFFER_MIN_EXPERT_SKILLS:
        avg_endorsements = (
            sum(s.get("endorsements", 0) for s in expert_skills) / len(expert_skills)
        )
        keyword_stuffer = avg_endorsements <= KEYWORD_STUFFER_MAX_AVG_ENDORSEMENTS
    else:
        keyword_stuffer = False

    # --- CV/Speech dominance ---
    cv_speech_count = sum(
        1 for s in skills if _skill_matches(s.get("name", ""), CV_SPEECH_SET)
    )
    cv_speech_only = cv_speech_count >= 3 and cv_speech_count >= len(skills) * 0.5

    # --- Required skill matching ---
    required_score = 0.0
    matched_required: list[str] = []
    max_possible_required = len(REQUIRED_SKILL_SET)

    for skill in skills:
        name = skill.get("name", "")
        if _skill_matches(name, REQUIRED_SKILL_SET):
            # Trust multiplier: endorsements + duration
            endorsements = skill.get("endorsements", 0)
            duration = skill.get("duration_months", 0)
            trust = 1.0 if (endorsements >= 5 and duration >= 12) else 0.65
            weight = proficiency_weight(skill.get("proficiency", "beginner")) * trust
            required_score += weight
            matched_required.append(name)

    # Normalize: each matched skill at full weight (1.0) would give max
    # Cap at the number of distinct required domains (not individual keywords)
    required_score_normalized = clamp(required_score / max(10, len(matched_required) + 5))

    # --- Preferred skill matching ---
    preferred_score = 0.0
    matched_preferred: list[str] = []

    for skill in skills:
        name = skill.get("name", "")
        if _skill_matches(name, PREFERRED_SKILL_SET):
            weight = proficiency_weight(skill.get("proficiency", "beginner")) * 0.7
            preferred_score += weight
            matched_preferred.append(name)

    preferred_score_normalized = clamp(preferred_score / max(8, len(matched_preferred) + 4))

    return {
        "required_match_score": required_score_normalized,
        "preferred_match_score": preferred_score_normalized,
        "keyword_stuffer_flag": keyword_stuffer,
        "cv_speech_only_flag": cv_speech_only,
        "matched_required": matched_required,
        "matched_preferred": matched_preferred,
    }


# =============================================================================
# Education
# =============================================================================

def compute_education_score(education: list[dict]) -> dict[str, float]:
    """
    Compute education relevance score.

    Returns:
        dict: {"education_score": float [0,1], "highest_tier": str}
    """
    if not education:
        return {"education_score": 0.3, "highest_tier": "unknown"}

    best_score = 0.0
    highest_tier = "unknown"

    for edu in education:
        tier = edu.get("tier", "unknown")
        tier_score = EDUCATION_TIER_SCORES.get(tier, 0.4)

        # Field relevance
        field = edu.get("field_of_study", "").lower()
        field_score = 0.4   # default for unknown fields
        for known_field, score in RELEVANT_FIELDS_OF_STUDY.items():
            if known_field in field or field in known_field:
                field_score = score
                break

        # Degree level bonus
        degree = edu.get("degree", "").lower()
        if any(d in degree for d in ["phd", "ph.d", "doctorate"]):
            degree_bonus = 0.10   # slight bonus but combined with researcher penalty
        elif any(d in degree for d in ["m.tech", "m.e.", "m.s.", "msc", "m.sc", "mba"]):
            degree_bonus = 0.08
        elif any(d in degree for d in ["b.tech", "b.e.", "be", "bsc", "b.sc"]):
            degree_bonus = 0.0
        else:
            degree_bonus = 0.0

        combined = clamp(tier_score * 0.5 + field_score * 0.4 + degree_bonus + 0.1)
        if combined > best_score:
            best_score = combined
            highest_tier = tier

    return {"education_score": best_score, "highest_tier": highest_tier}


# =============================================================================
# Certifications
# =============================================================================

RELEVANT_CERT_KEYWORDS = [
    "aws", "gcp", "azure", "tensorflow", "pytorch",
    "machine learning", "deep learning", "data science",
    "mlops", "kubernetes", "databricks", "snowflake",
    "professional", "associate",  # AWS/GCP levels
]


def compute_certification_score(certifications: list[dict]) -> float:
    """
    Return a certification bonus in [0, 0.3].
    Each relevant cert adds 0.1, capped at 0.3.
    """
    if not certifications:
        return 0.0

    bonus = 0.0
    for cert in certifications:
        name = cert.get("name", "").lower()
        issuer = cert.get("issuer", "").lower()
        combined = name + " " + issuer
        if any(kw in combined for kw in RELEVANT_CERT_KEYWORDS):
            bonus += 0.10

    return clamp(bonus, 0.0, 0.30)


# =============================================================================
# Profile Completeness
# =============================================================================

def compute_profile_completeness(candidate: dict) -> float:
    """Return normalized profile completeness in [0, 1]."""
    score = candidate.get("redrob_signals", {}).get("profile_completeness_score", 50)
    return clamp(score / 100.0)


# =============================================================================
# Main Profile Feature Extractor
# =============================================================================

def extract_profile_features(candidate: dict) -> dict:
    """
    Extract all profile-level features for a single candidate.

    Returns:
        dict of normalized feature values.
    """
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])
    certifications = candidate.get("certifications", [])

    skill_feats = compute_skill_match_score(skills)
    edu_feats = compute_education_score(education)
    cert_score = compute_certification_score(certifications)
    completeness = compute_profile_completeness(candidate)

    # Combined skill score (required has much higher weight than preferred)
    combined_skill = (
        0.80 * skill_feats["required_match_score"]
        + 0.20 * skill_feats["preferred_match_score"]
    )

    return {
        "skill_match_score": clamp(combined_skill),
        "required_match_score": skill_feats["required_match_score"],
        "preferred_match_score": skill_feats["preferred_match_score"],
        "keyword_stuffer_flag": skill_feats["keyword_stuffer_flag"],
        "cv_speech_only_flag": skill_feats["cv_speech_only_flag"],
        "matched_required": skill_feats["matched_required"],
        "matched_preferred": skill_feats["matched_preferred"],
        "education_score": edu_feats["education_score"],
        "highest_education_tier": edu_feats["highest_tier"],
        "certification_score": cert_score,
        "profile_completeness": completeness,
    }

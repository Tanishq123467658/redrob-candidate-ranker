"""
career_features.py — Stage 3b: Career trajectory feature extraction.

Analyzes career history for: consulting vs product ratio, production ML
experience, tenure stability, role progression, technical domain concentration,
and title-chaser detection.
"""

from __future__ import annotations

import re
from datetime import date
from loguru import logger

from src.config import (
    CONSULTING_COMPANIES,
    PRODUCT_COMPANY_SIGNALS,
    PRODUCTION_KEYWORDS,
    RESEARCH_KEYWORDS,
    MIN_PRODUCTION_ML_MONTHS,
    REFERENCE_DATE,
)
from src.utils import (
    parse_date,
    days_since,
    months_between,
    normalize_text,
    clamp,
    safe_divide,
    text_contains_any,
    count_keyword_hits,
)


# =============================================================================
# Company Classification
# =============================================================================

ML_ROLE_KEYWORDS = [
    "machine learning", "ml", "ai", "data scientist", "research scientist",
    "nlp", "deep learning", "applied scientist", "ai engineer",
    "ranking", "search", "recommendation", "retrieval", "embeddings",
]

MANAGEMENT_ONLY_KEYWORDS = [
    "hr manager", "marketing manager", "operations manager",
    "sales executive", "accountant", "content writer",
    "graphic designer", "customer support", "civil engineer",
    "mechanical engineer", "project manager",
]


def _is_consulting_company(company_name: str) -> bool:
    """True if company name matches any consulting firm in the list."""
    normalized = normalize_text(company_name)
    return any(c in normalized for c in CONSULTING_COMPANIES)


def _is_product_company(company_name: str) -> bool:
    """True if company name matches known product company signals."""
    normalized = normalize_text(company_name)
    return any(p in normalized for p in PRODUCT_COMPANY_SIGNALS)


def _is_ml_role(title: str, description: str) -> bool:
    """True if the role is an ML/AI/Data role."""
    text = normalize_text(f"{title} {description}")
    return text_contains_any(text, ML_ROLE_KEYWORDS)


def _is_management_only_role(title: str) -> bool:
    """True if title is clearly non-technical management/admin."""
    t = normalize_text(title)
    return any(kw in t for kw in MANAGEMENT_ONLY_KEYWORDS)


# =============================================================================
# Core Career Feature Extraction
# =============================================================================

def extract_career_features(candidate: dict) -> dict:
    """
    Extract all career trajectory features for a single candidate.

    Returns dict with:
        consulting_ratio: float [0,1] — fraction of career at consulting firms
        production_ml_months: int — months in ML roles at non-consulting companies
        production_ml_ratio: float [0,1] — fraction of career in ML at product cos
        career_trajectory_score: float [0,1] — composite career quality score
        title_chaser_flag: bool
        pure_researcher_flag: bool
        management_heavy_flag: bool
        company_types: list — ["product", "consulting", "unknown"] per role
        has_product_company: bool
        total_career_months: int
    """
    career = candidate.get("career_history", [])
    profile = candidate.get("profile", {})
    stated_yoe = profile.get("years_of_experience", 0)

    if not career:
        return _empty_career_features()

    # -------------------------------------------------------------------------
    # Per-role analysis
    # -------------------------------------------------------------------------
    total_months = 0
    consulting_months = 0
    product_months = 0
    ml_at_product_months = 0
    ml_at_consulting_months = 0
    research_months = 0
    management_months = 0
    company_types: list[str] = []
    company_switch_dates: list[date] = []

    for role in career:
        company = role.get("company", "")
        title = role.get("title", "")
        desc = role.get("description", "")
        duration = role.get("duration_months", 0)

        is_consulting = _is_consulting_company(company)
        is_product = _is_product_company(company)
        is_ml = _is_ml_role(title, desc)
        is_management = _is_management_only_role(title)

        # Research detection
        desc_lower = normalize_text(desc)
        title_lower = normalize_text(title)
        has_research_signals = text_contains_any(
            f"{title_lower} {desc_lower}", RESEARCH_KEYWORDS
        )
        has_production_signals = text_contains_any(
            f"{desc_lower}", PRODUCTION_KEYWORDS
        )

        total_months += duration
        if is_consulting:
            consulting_months += duration
            company_types.append("consulting")
        elif is_product:
            product_months += duration
            company_types.append("product")
        else:
            company_types.append("unknown")

        if is_ml and not is_consulting:
            ml_at_product_months += duration
        if is_ml and is_consulting:
            ml_at_consulting_months += duration
        if has_research_signals and not has_production_signals:
            research_months += duration
        if is_management:
            management_months += duration

        # Track for tenure/title analysis
        start = parse_date(role.get("start_date"))
        if start:
            company_switch_dates.append(start)

    # -------------------------------------------------------------------------
    # Ratios
    # -------------------------------------------------------------------------
    safe_total = max(total_months, 1)
    consulting_ratio = safe_divide(consulting_months, safe_total)
    production_ml_ratio = safe_divide(ml_at_product_months, safe_total)
    research_ratio = safe_divide(research_months, safe_total)
    management_ratio = safe_divide(management_months, safe_total)
    has_product_company = product_months > 0 or (
        consulting_ratio < 0.8 and ml_at_product_months > 0
    )

    # -------------------------------------------------------------------------
    # Title-chaser detection
    # ≥3 company switches in last 4 years with ascending title scope
    # -------------------------------------------------------------------------
    recent_switches = 0
    if company_switch_dates:
        four_years_ago = parse_date(REFERENCE_DATE)
        if four_years_ago:
            from datetime import timedelta
            cutoff = date(four_years_ago.year - 4, four_years_ago.month, four_years_ago.day)
            recent_switches = sum(1 for d in company_switch_dates if d >= cutoff)
    title_chaser = recent_switches >= 4 and len(career) >= 4

    # -------------------------------------------------------------------------
    # Pure researcher detection
    # -------------------------------------------------------------------------
    pure_researcher = research_ratio >= 0.7 and ml_at_product_months < 12

    # -------------------------------------------------------------------------
    # Career trajectory composite score
    # -------------------------------------------------------------------------
    # Component 1: ML at product companies (most important)
    ml_product_score = clamp(ml_at_product_months / max(MIN_PRODUCTION_ML_MONTHS, 1))

    # Component 2: Seniority from YoE (sweet spot: 5–9 years)
    yoe = stated_yoe or (total_months / 12)
    if 5 <= yoe <= 9:
        exp_score = 1.0
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        exp_score = 0.80
    elif 3 <= yoe < 4 or 12 < yoe <= 15:
        exp_score = 0.60
    elif yoe < 3:
        exp_score = 0.30
    else:
        exp_score = 0.50   # very senior, may have drifted into arch roles

    # Component 3: Consulting penalty
    if consulting_ratio > 0.9:
        consulting_penalty = 0.10
    elif consulting_ratio > 0.6:
        consulting_penalty = 0.40
    elif consulting_ratio > 0.3:
        consulting_penalty = 0.70
    else:
        consulting_penalty = 1.0

    # Component 4: Research penalty (some research is OK)
    if pure_researcher:
        research_penalty = 0.40
    elif research_ratio > 0.4:
        research_penalty = 0.70
    else:
        research_penalty = 1.0

    career_trajectory_score = clamp(
        (
            0.50 * ml_product_score
            + 0.25 * exp_score
            + 0.15 * (1.0 - consulting_ratio)
            + 0.10 * (1.0 - clamp(research_ratio * 0.5))
        )
        * consulting_penalty
        * research_penalty
    )

    return {
        "consulting_ratio": consulting_ratio,
        "production_ml_months": ml_at_product_months,
        "production_ml_ratio": production_ml_ratio,
        "career_trajectory_score": career_trajectory_score,
        "title_chaser_flag": title_chaser,
        "pure_researcher_flag": pure_researcher,
        "management_heavy_flag": management_ratio >= 0.6,
        "company_types": company_types,
        "has_product_company": has_product_company,
        "total_career_months": total_months,
        "years_of_experience": yoe,
        "consulting_months": consulting_months,
        "ml_at_product_months": ml_at_product_months,
        "recent_switches_4yr": recent_switches,
    }


def _empty_career_features() -> dict:
    return {
        "consulting_ratio": 0.5,
        "production_ml_months": 0,
        "production_ml_ratio": 0.0,
        "career_trajectory_score": 0.1,
        "title_chaser_flag": False,
        "pure_researcher_flag": False,
        "management_heavy_flag": False,
        "company_types": [],
        "has_product_company": False,
        "total_career_months": 0,
        "years_of_experience": 0,
        "consulting_months": 0,
        "ml_at_product_months": 0,
        "recent_switches_4yr": 0,
    }

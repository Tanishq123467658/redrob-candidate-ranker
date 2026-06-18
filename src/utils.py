"""
utils.py — Shared text normalization, date math, and logging utilities
used across all pipeline stages.
"""

from __future__ import annotations

import re
import logging
from datetime import date, datetime
from typing import Optional

from loguru import logger


# =============================================================================
# Logging Setup
# =============================================================================

def setup_logger(level: str = "INFO") -> None:
    """Configure loguru for the pipeline."""
    import sys
    logger.remove()
    
    # Reconfigure sys.stdout to use utf-8 with replacement for invalid chars (e.g. on Windows cp1252)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    logger.add(
        sink=sys.stdout,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        colorize=False,
    )
    logger.add(
        "ranking_pipeline.log",
        level="DEBUG",
        rotation="10 MB",
        retention="3 days",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
    )


# =============================================================================
# Text Normalization
# =============================================================================

def normalize_text(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation for BM25 indexing."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s\-+#]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_skill_name(skill: str) -> str:
    """Normalize skill names for matching: lowercase, remove hyphens, collapse spaces."""
    return re.sub(r"[\s\-_]+", " ", skill.lower()).strip()


def build_candidate_text(candidate: dict) -> str:
    """
    Build a single text document from a candidate record for BM25 / embedding.
    Concatenates: title, headline, summary, skill names, career descriptions.
    """
    parts: list[str] = []

    profile = candidate.get("profile", {})
    parts.append(profile.get("current_title", ""))
    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))
    parts.append(profile.get("current_company", ""))
    parts.append(profile.get("current_industry", ""))

    for skill in candidate.get("skills", []):
        parts.append(skill.get("name", ""))

    for role in candidate.get("career_history", []):
        parts.append(role.get("title", ""))
        parts.append(role.get("company", ""))
        parts.append(role.get("description", ""))

    for edu in candidate.get("education", []):
        parts.append(edu.get("field_of_study", ""))
        parts.append(edu.get("degree", ""))

    for cert in candidate.get("certifications", []):
        parts.append(cert.get("name", ""))

    return " ".join(p for p in parts if p)


def build_candidate_text_short(candidate: dict) -> str:
    """
    Shorter candidate representation for cross-encoder input.
    Title + headline + summary only (to fit within token limits).
    """
    profile = candidate.get("profile", {})
    skills_top = ", ".join(
        s["name"] for s in candidate.get("skills", [])[:10]
    )
    career_summary = " | ".join(
        f"{r['title']} at {r['company']}"
        for r in candidate.get("career_history", [])[:3]
    )
    return (
        f"{profile.get('current_title', '')}. "
        f"{profile.get('headline', '')}. "
        f"{profile.get('summary', '')[:400]} "
        f"Skills: {skills_top}. "
        f"Career: {career_summary}"
    )


def build_candidate_text_very_short(candidate: dict) -> str:
    """
    Very compact candidate representation (title + headline + top 8 skills)
    for fast dense embedding retrieval on CPU.
    """
    profile = candidate.get("profile", {})
    skills_top = ", ".join(
        s["name"] for s in candidate.get("skills", [])[:8]
    )
    return (
        f"{profile.get('current_title', '')} | "
        f"{profile.get('headline', '')} | "
        f"Skills: {skills_top}"
    )


# =============================================================================
# Date Math
# =============================================================================

def parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse ISO date string → date object. Returns None on failure."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def days_since(date_str: Optional[str], reference: str = "2026-06-17") -> int:
    """
    Return number of days between date_str and reference date.
    Returns 9999 if date_str is None (treated as very old).
    """
    d = parse_date(date_str)
    ref = parse_date(reference)
    if d is None or ref is None:
        return 9999
    return max(0, (ref - d).days)


def months_between(start_str: Optional[str], end_str: Optional[str],
                   reference: str = "2026-06-17") -> int:
    """Return number of months between start and end (or reference if end is None)."""
    start = parse_date(start_str)
    if start is None:
        return 0
    end = parse_date(end_str) or parse_date(reference)
    delta_days = (end - start).days
    return max(0, delta_days // 30)


# =============================================================================
# Scoring Utilities
# =============================================================================

def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, value))


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns `default` when denominator is zero."""
    if denominator == 0:
        return default
    return numerator / denominator


def min_max_normalize(values: list[float]) -> list[float]:
    """Normalize a list of floats to [0, 1] range."""
    if not values:
        return values
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


# =============================================================================
# Skill Matching Utilities
# =============================================================================

def skills_contain(candidate_skills: list[dict], target_terms: list[str]) -> bool:
    """Return True if any candidate skill name matches any of the target terms."""
    normalized_targets = {normalize_skill_name(t) for t in target_terms}
    for skill in candidate_skills:
        name = normalize_skill_name(skill.get("name", ""))
        if name in normalized_targets:
            return True
        # Partial match: target is substring of skill or vice versa
        for t in normalized_targets:
            if t in name or name in t:
                return True
    return False


def text_contains_any(text: str, keywords: list[str]) -> bool:
    """Return True if text contains any keyword (case-insensitive)."""
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def count_keyword_hits(text: str, keywords: list[str]) -> int:
    """Count how many distinct keywords appear in text."""
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw.lower() in text_lower)


def proficiency_weight(proficiency: str) -> float:
    """Map proficiency string to numeric weight."""
    mapping = {
        "expert":       1.00,
        "advanced":     0.80,
        "intermediate": 0.50,
        "beginner":     0.20,
    }
    return mapping.get(proficiency.lower(), 0.30)

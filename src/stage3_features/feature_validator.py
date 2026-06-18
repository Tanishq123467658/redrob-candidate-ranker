"""
feature_validator.py — Stage 3f: Sanity checks, missing value handling,
and validation of the feature matrix before Stage 4 reranking.
"""

from __future__ import annotations

from loguru import logger


EXPECTED_FLOAT_FEATURES = [
    "skill_match_score",
    "required_match_score",
    "preferred_match_score",
    "education_score",
    "certification_score",
    "profile_completeness",
    "career_trajectory_score",
    "consulting_ratio",
    "production_ml_ratio",
    "behavioral_aggregate_score",
    "recruiter_response_rate_score",
    "notice_period_score",
    "github_activity_score_norm",
    "recent_activity_score",
    "production_systems_experience_score",
    "retrieval_systems_expertise_score",
    "embeddings_and_vectors_score",
    "ranking_evaluation_score",
    "github_quality_indicator",
]

EXPECTED_BOOL_FEATURES = [
    "keyword_stuffer_flag",
    "cv_speech_only_flag",
    "title_chaser_flag",
    "pure_researcher_flag",
    "management_heavy_flag",
    "has_product_company",
    "honeypot_flag",
]

NEUTRAL_DEFAULTS: dict[str, float] = {f: 0.5 for f in EXPECTED_FLOAT_FEATURES}
# Features where 0.0 is a safer neutral than 0.5
NEUTRAL_DEFAULTS.update({
    "consulting_ratio": 0.3,
    "certification_score": 0.0,
    "production_ml_ratio": 0.1,
})


def validate_and_impute(feature_dict: dict, candidate_id: str = "") -> dict:
    """
    Validate a single candidate's feature dict and fill missing values.

    Args:
        feature_dict: Raw feature dict from Stage 3 extractors.
        candidate_id: For logging purposes.

    Returns:
        Validated and imputed feature dict.
    """
    result = dict(feature_dict)
    imputed: list[str] = []

    for feat in EXPECTED_FLOAT_FEATURES:
        if feat not in result or result[feat] is None:
            result[feat] = NEUTRAL_DEFAULTS.get(feat, 0.5)
            imputed.append(feat)
        else:
            val = result[feat]
            if not isinstance(val, (int, float)):
                result[feat] = NEUTRAL_DEFAULTS.get(feat, 0.5)
                imputed.append(feat)
            elif not (0.0 <= float(val) <= 1.0):
                result[feat] = max(0.0, min(1.0, float(val)))

    for feat in EXPECTED_BOOL_FEATURES:
        if feat not in result or result[feat] is None:
            result[feat] = False
            imputed.append(feat)

    if imputed and candidate_id:
        logger.debug(f"{candidate_id}: imputed {len(imputed)} features: {imputed[:5]}")

    # Log warning if >50% features were imputed (likely a data issue)
    impute_ratio = len(imputed) / len(EXPECTED_FLOAT_FEATURES + EXPECTED_BOOL_FEATURES)
    if impute_ratio > 0.5:
        logger.warning(
            f"{candidate_id}: High imputation rate {impute_ratio:.0%} — "
            f"check candidate data quality"
        )

    return result


def validate_feature_matrix(feature_matrix: list[dict]) -> dict[str, int]:
    """
    Run sanity checks on the full feature matrix.

    Returns:
        Summary statistics dict.
    """
    logger.info(f"Validating feature matrix for {len(feature_matrix):,} candidates…")

    issues = {
        "missing_features": 0,
        "out_of_range": 0,
        "honeypots": 0,
        "keyword_stuffers": 0,
        "pure_consultants": 0,
        "inactive": 0,
    }

    for feats in feature_matrix:
        # Count flags
        if feats.get("honeypot_flag", False):
            issues["honeypots"] += 1
        if feats.get("keyword_stuffer_flag", False):
            issues["keyword_stuffers"] += 1
        if feats.get("consulting_ratio", 0) > 0.9:
            issues["pure_consultants"] += 1
        if feats.get("recent_activity_score", 1.0) < 0.30:
            issues["inactive"] += 1

        # Check ranges
        for feat in EXPECTED_FLOAT_FEATURES:
            val = feats.get(feat)
            if val is None:
                issues["missing_features"] += 1
            elif not (0.0 <= float(val) <= 1.0):
                issues["out_of_range"] += 1

    logger.info(
        f"Feature matrix validation: "
        f"honeypots={issues['honeypots']}, "
        f"keyword_stuffers={issues['keyword_stuffers']}, "
        f"pure_consultants={issues['pure_consultants']}, "
        f"inactive={issues['inactive']}"
    )
    return issues

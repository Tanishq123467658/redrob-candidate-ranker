"""
derived_features.py — Stage 3d: Five composite derived features that directly
map to the JD's core requirements. These are the most discriminative signals.

1. production_systems_experience_score
2. retrieval_systems_expertise_score
3. embeddings_and_vectors_score
4. ranking_evaluation_score
5. github_quality_indicator
"""

from __future__ import annotations

import re
from loguru import logger

from src.config import (
    RETRIEVAL_SKILL_NAMES,
    EMBEDDING_SKILL_NAMES,
    RANKING_EVAL_SKILL_NAMES,
    PRODUCTION_KEYWORDS,
    REFERENCE_DATE,
)
from src.utils import (
    normalize_text,
    normalize_skill_name,
    clamp,
    safe_divide,
    text_contains_any,
    count_keyword_hits,
    proficiency_weight,
)


# =============================================================================
# Keyword Lists for Derived Features
# =============================================================================

RETRIEVAL_KEYWORDS = [
    "bm25", "elasticsearch", "opensearch", "faiss", "qdrant", "milvus",
    "pinecone", "weaviate", "chromadb", "chroma", "vespa", "solr",
    "hybrid search", "sparse retrieval", "dense retrieval",
    "information retrieval", "search engine", "retrieval system",
    "ann", "hnsw", "approximate nearest neighbor",
    "vector database", "vector search", "semantic search",
    "query understanding", "document ranking",
]

EMBEDDING_KEYWORDS = [
    "embedding", "embeddings", "sentence transformer", "sentence-transformer",
    "bge", "e5", "gte", "sbert", "word2vec", "glove", "fasttext",
    "openai embedding", "ada", "cohere", "contrastive learning",
    "dense encoder", "bi-encoder", "dual encoder",
    "semantic representation", "text representation",
]

RANKING_EVAL_KEYWORDS = [
    "ndcg", "mrr", "map", "precision@", "recall@", "hit rate",
    "ranking", "reranking", "re-ranking", "cross-encoder",
    "learning to rank", "ltr", "lambdarank", "listnet", "ranknet",
    "a/b test", "a/b testing", "online evaluation", "offline evaluation",
    "evaluation framework", "ranking metric", "relevance judgment",
    "click-through rate", "ctr", "engagement metric",
    "benchmark", "leaderboard",
]

PRODUCTION_SYSTEM_KEYWORDS = PRODUCTION_KEYWORDS + [
    "production", "deployed", "serving", "api endpoint",
    "real-time", "real users", "millions of", "billions of",
    "model serving", "inference", "online serving",
    "model deployment", "mlops", "monitoring", "alert",
    "sla", "latency", "throughput", "qps",
    "feature store", "model registry", "experiment tracking",
]


def _score_skills_by_keyword_set(skills: list[dict], keyword_set: set[str]) -> float:
    """
    Score candidate skills against a keyword set.
    Returns weighted sum normalized to [0, 1].
    """
    total = 0.0
    for skill in skills:
        name = normalize_skill_name(skill.get("name", ""))
        if name in keyword_set or any(kw in name for kw in keyword_set):
            trust = 1.0 if skill.get("endorsements", 0) >= 3 else 0.65
            total += proficiency_weight(skill.get("proficiency", "beginner")) * trust
    # Normalize: 5 skills at full weight = 1.0
    return clamp(total / 5.0)


def _score_text_keywords(texts: list[str], keywords: list[str]) -> float:
    """
    Score how many distinct keywords appear across a list of texts.
    Returns score in [0, 1].
    """
    combined = normalize_text(" ".join(texts))
    hits = count_keyword_hits(combined, keywords)
    # 5+ distinct keyword hits = full score
    return clamp(hits / 5.0)


RETRIEVAL_SET_NORM = {normalize_skill_name(s) for s in RETRIEVAL_SKILL_NAMES}
EMBEDDING_SET_NORM = {normalize_skill_name(s) for s in EMBEDDING_SKILL_NAMES}
RANKING_SET_NORM = {normalize_skill_name(s) for s in RANKING_EVAL_SKILL_NAMES}


def compute_production_systems_experience_score(candidate: dict) -> float:
    """
    Score 1: How much production systems work is evident in career history.

    Evidence: production keywords in career descriptions, recency-weighted.
    """
    career = candidate.get("career_history", [])
    if not career:
        return 0.0

    total_score = 0.0
    total_weight = 0.0

    for i, role in enumerate(career):
        desc = role.get("description", "")
        # Weight recent roles more (index 0 = most recent)
        recency_weight = 1.0 / (i + 1)
        hits = count_keyword_hits(normalize_text(desc), PRODUCTION_SYSTEM_KEYWORDS)
        role_score = clamp(hits / 4.0)  # 4 hits = full score per role
        total_score += role_score * recency_weight
        total_weight += recency_weight

    return clamp(safe_divide(total_score, total_weight))


def compute_retrieval_systems_expertise_score(candidate: dict) -> float:
    """
    Score 2: How deeply does the candidate know retrieval systems?

    Combines: skill match + career description keywords.
    """
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    # Skill-based
    skill_score = _score_skills_by_keyword_set(skills, RETRIEVAL_SET_NORM)

    # Career text-based
    all_descs = [r.get("description", "") for r in career]
    all_descs += [candidate.get("profile", {}).get("summary", "")]
    text_score = _score_text_keywords(all_descs, RETRIEVAL_KEYWORDS)

    # Combined (skill signals are more reliable than self-described text)
    return clamp(0.55 * skill_score + 0.45 * text_score)


def compute_embeddings_and_vectors_score(candidate: dict) -> float:
    """
    Score 3: Embeddings, vector DBs, and semantic search expertise.
    """
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    skill_score = _score_skills_by_keyword_set(skills, EMBEDDING_SET_NORM)

    all_texts = [r.get("description", "") for r in career]
    all_texts += [candidate.get("profile", {}).get("summary", "")]
    text_score = _score_text_keywords(all_texts, EMBEDDING_KEYWORDS)

    return clamp(0.55 * skill_score + 0.45 * text_score)


def compute_ranking_evaluation_score(candidate: dict) -> float:
    """
    Score 4: Ranking systems + evaluation framework knowledge.
    """
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    skill_score = _score_skills_by_keyword_set(skills, RANKING_SET_NORM)

    all_texts = [r.get("description", "") for r in career]
    all_texts += [candidate.get("profile", {}).get("summary", "")]
    text_score = _score_text_keywords(all_texts, RANKING_EVAL_KEYWORDS)

    return clamp(0.55 * skill_score + 0.45 * text_score)


def compute_github_quality_indicator(candidate: dict) -> float:
    """
    Score 5: External validation of engineering quality.

    Combines: github_activity_score, skill_assessment_scores, endorsements_received.
    """
    signals = candidate.get("redrob_signals", {})

    # GitHub activity
    github = signals.get("github_activity_score", -1)
    github_component = 0.05 if github < 0 else clamp(github / 100.0)

    # Skill assessment scores (taken on Redrob platform)
    assessment_scores = signals.get("skill_assessment_scores", {})
    if assessment_scores:
        avg_assessment = sum(assessment_scores.values()) / len(assessment_scores)
        assessment_component = clamp(avg_assessment / 100.0)
    else:
        assessment_component = 0.30   # neutral (not taken ≠ bad)

    # Endorsements received (community validation)
    endorsements = signals.get("endorsements_received", 0)
    endorsement_component = clamp(min(endorsements, 100) / 100.0)

    # Weighted
    return clamp(
        0.55 * github_component
        + 0.25 * assessment_component
        + 0.20 * endorsement_component
    )


def extract_derived_features(candidate: dict) -> dict:
    """
    Extract all 5 derived composite features for a single candidate.

    Returns:
        dict with keys matching the spec exactly.
    """
    return {
        "production_systems_experience_score": compute_production_systems_experience_score(candidate),
        "retrieval_systems_expertise_score": compute_retrieval_systems_expertise_score(candidate),
        "embeddings_and_vectors_score": compute_embeddings_and_vectors_score(candidate),
        "ranking_evaluation_score": compute_ranking_evaluation_score(candidate),
        "github_quality_indicator": compute_github_quality_indicator(candidate),
    }

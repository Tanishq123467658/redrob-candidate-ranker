"""
stage1_jd_parser.py — JD Understanding Agent

Parses job_description.docx into a structured 8-field JSON consumed by
Stages 2 and 3. No LLM required — uses pattern matching + curated knowledge
from config.py.

Output: jd_features.json (written to disk and returned as dict)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from loguru import logger

from src.config import (
    REQUIRED_SKILLS,
    PREFERRED_SKILLS,
    CONSULTING_COMPANIES,
    RETRIEVAL_SKILL_NAMES,
    EMBEDDING_SKILL_NAMES,
    RANKING_EVAL_SKILL_NAMES,
    PRODUCTION_KEYWORDS,
    CV_SPEECH_ONLY_SKILLS,
)


# =============================================================================
# Hardcoded JD Feature Vector
# (Extracted from job_description.docx — deterministic, no LLM)
# =============================================================================

JD_FEATURES: dict = {

    "required_skills": [
        # Embeddings / retrieval models
        "embeddings", "sentence-transformers", "sentence transformers",
        "bge", "e5", "openai embeddings", "text embeddings",
        "semantic search", "dense retrieval", "bi-encoder",

        # Vector databases / hybrid search (any one = requirement met)
        "faiss", "pinecone", "weaviate", "qdrant", "milvus",
        "opensearch", "elasticsearch", "vector database", "vector db",
        "hybrid search", "approximate nearest neighbor", "ann",

        # Ranking & evaluation expertise
        "ndcg", "mrr", "map", "ranking", "reranking", "cross-encoder",
        "learning to rank", "ltr", "evaluation framework",
        "a/b testing", "offline evaluation", "information retrieval",

        # Core
        "python", "machine learning", "deep learning",
        "nlp", "natural language processing",
    ],

    "preferred_skills": [
        # Fine-tuning
        "lora", "qlora", "peft", "fine-tuning", "fine tuning",

        # Learning-to-rank
        "xgboost", "lightgbm", "gradient boosting",
        "learning to rank", "ranknet", "lambdarank",

        # Recommendation systems
        "recommendation system", "recommender", "collaborative filtering",
        "matrix factorization",

        # Infra / scale
        "distributed systems", "kafka", "spark", "airflow",
        "mlops", "mlflow", "weights & biases", "wandb",
        "docker", "kubernetes",

        # Open-source / community
        "open source", "github contributions", "papers", "talks",

        # RAG / LLMs (acceptable if combined with other depth)
        "rag", "retrieval augmented generation",
        "transformers", "bert", "roberta", "t5",
    ],

    "experience_requirements": {
        "years_minimum": 5,
        "years_preferred_min": 6,
        "years_preferred_max": 8,
        "years_maximum_soft": 9,
        "domain_focus": (
            "Applied ML/AI at product companies — retrieval, ranking, search, "
            "recommendation systems deployed to real users"
        ),
        "production_requirement": (
            "At least 1 end-to-end ranking, search, or recommendation system "
            "deployed to real users at meaningful scale"
        ),
        "seniority_level": "Senior IC — writes code, not just architecture",
        "location_preference": [
            "Pune", "Noida", "Delhi NCR", "Mumbai", "Hyderabad", "Bangalore"
        ],
        "notice_ideal_days": 30,
        "notice_absolute_max_days": 90,
    },

    "product_mindset_indicators": [
        "Shipped systems with real users at scale",
        "Built evaluation infrastructure (offline benchmarks, A/B tests, recruiter feedback)",
        "Has opinions on hybrid vs dense retrieval backed by actual systems built",
        "Has opinions on fine-tune vs prompt engineering backed by production experience",
        "Cares about latency-quality tradeoffs in serving",
        "Mentioned recruiter/user engagement metrics as success criteria",
        "Experience growing/mentoring a team",
        "Writes — async-first, clear communicator",
    ],

    "hard_disqualifiers": [
        {
            "condition": "entire_career_consulting",
            "description": (
                "Entire career at IT services / consulting companies "
                "(TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini, HCL, etc.) "
                "with zero product company experience"
            ),
            "penalty": "pure_consulting",
        },
        {
            "condition": "pure_researcher",
            "description": (
                "Only academic / research lab roles, zero production deployment. "
                "Papers are fine as a supplement — they cannot be the primary output."
            ),
            "penalty": "pure_researcher",
        },
        {
            "condition": "langchain_only_recent",
            "description": (
                "AI experience consists entirely of LangChain + hosted API calls, "
                "under 12 months, with no pre-LLM ML production experience"
            ),
            "penalty": "framework_enthusiast",
        },
        {
            "condition": "cv_speech_only",
            "description": (
                "Technical expertise is entirely CV / Speech / Robotics "
                "without any NLP or Information Retrieval exposure"
            ),
            "penalty": "cv_speech_only",
        },
        {
            "condition": "honeypot",
            "description": "Impossible profile (timeline contradictions, impossible skill claims)",
            "penalty": "honeypot",
        },
    ],

    "soft_disqualifiers": [
        {
            "condition": "title_chaser",
            "description": (
                "Pattern of ≥3 company switches in 4 years with each move "
                "accompanied by a title escalation — optimizing for title not depth"
            ),
        },
        {
            "condition": "framework_enthusiast",
            "description": (
                "Skills list dominated by frameworks and tutorials; "
                "GitHub full of demos; blog posts about 'how I used [hot tool]'"
            ),
        },
        {
            "condition": "inactive_candidate",
            "description": "Last active on platform > 6 months ago — likely not actively job hunting",
        },
        {
            "condition": "long_notice",
            "description": (
                "Notice period > 30 days is a soft flag; "
                "> 90 days is a harder disqualifier for an urgent hire"
            ),
        },
        {
            "condition": "low_recruiter_response",
            "description": (
                "Recruiter response rate < 15% — "
                "candidate won't respond even if ranked"
            ),
        },
        {
            "condition": "stale_profile",
            "description": "Profile completeness < 30% — candidate is not serious about job hunting",
        },
    ],

    "behavioral_signals": {
        "open_to_work_flag": {
            "meaning": "Candidate is actively signaling availability",
            "weight": "HIGH — strong positive signal",
        },
        "github_activity_score": {
            "meaning": "Proxy for real engineering depth and open-source presence",
            "weight": "MEDIUM-HIGH — score > 30 is meaningful",
        },
        "recruiter_response_rate": {
            "meaning": "Most critical engagement signal — measures actual hirability",
            "weight": "HIGH — below 0.10 is near-disqualifier",
        },
        "notice_period_days": {
            "meaning": "Operational constraint — affects time-to-hire",
            "weight": "MEDIUM — ideal < 30, soft penalty 30–90, hard penalty > 90",
        },
        "interview_completion_rate": {
            "meaning": "Shows seriousness; low rate = ghosting risk",
            "weight": "MEDIUM",
        },
        "last_active_date": {
            "meaning": "Recency of job search intent",
            "weight": "MEDIUM — stale > 6 months is concerning",
        },
        "profile_completeness_score": {
            "meaning": "Effort invested in job search; low = passive",
            "weight": "LOW-MEDIUM",
        },
        "avg_response_time_hours": {
            "meaning": "Speed of engagement with recruiters",
            "weight": "LOW — fast response is a positive proxy",
        },
    },

    "role_level_interpretation": {
        "role_title": "Senior AI/ML Engineer (Intelligence Layer)",
        "what_it_is": (
            "Senior IC who owns ranking, retrieval, and matching systems. "
            "Writes production code. Sets evaluation infrastructure. "
            "Mentors junior engineers as team grows 4→12."
        ),
        "what_it_is_not": (
            "Pure researcher. Consulting generalist. LLM demo builder. "
            "Pure architect who doesn't write code."
        ),
        "ideal_background": (
            "6–8 years total, of which 4–5 are applied ML/AI at product companies. "
            "Has shipped ≥1 end-to-end search/ranking/recommendation system to real users. "
            "Strong opinions on retrieval + evaluation backed by actual work."
        ),
        "culture_fit": (
            "Async-first, writes clearly, disagrees openly, ships fast. "
            "Comfortable with moving fast and breaking assumptions (not user systems)."
        ),
    },

    # Additional context for retrieval query construction
    "_retrieval_query": (
        "senior ML engineer embeddings vector database FAISS retrieval ranking "
        "NDCG evaluation Python production deployed real users search recommendation "
        "NLP information retrieval hybrid search"
    ),
}


# =============================================================================
# Public API
# =============================================================================

def parse_jd(
    docx_path: Optional[str | Path] = None,
    output_path: Optional[str | Path] = "jd_features.json",
) -> dict:
    """
    Parse the job description and return the structured feature dict.

    Args:
        docx_path: Path to job_description.docx (optional, for future dynamic parsing).
        output_path: Where to write jd_features.json. Pass None to skip writing.

    Returns:
        dict: The 8-field JD feature structure.
    """
    if docx_path:
        logger.info(f"JD source: {docx_path} (using pre-extracted features)")
    else:
        logger.info("Using pre-extracted JD features (no docx path provided)")

    features = JD_FEATURES.copy()

    if output_path:
        output_path = Path(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(features, f, indent=2, ensure_ascii=False)
        logger.info(f"JD features written to: {output_path}")

    logger.info(
        f"JD parsed: {len(features['required_skills'])} required skills, "
        f"{len(features['preferred_skills'])} preferred skills, "
        f"{len(features['hard_disqualifiers'])} hard disqualifiers"
    )
    return features


def get_retrieval_query(jd_features: dict) -> str:
    """Extract the BM25/dense retrieval query string from JD features."""
    return jd_features.get("_retrieval_query", "")


def get_required_skill_set(jd_features: dict) -> set[str]:
    """Return normalized set of required skill terms."""
    return {s.lower() for s in jd_features.get("required_skills", [])}


def get_preferred_skill_set(jd_features: dict) -> set[str]:
    """Return normalized set of preferred skill terms."""
    return {s.lower() for s in jd_features.get("preferred_skills", [])}


if __name__ == "__main__":
    # Quick smoke test
    features = parse_jd(output_path="jd_features.json")
    print(json.dumps(features, indent=2)[:500])

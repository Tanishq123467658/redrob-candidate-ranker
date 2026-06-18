"""
config.py — Central configuration for all weights, thresholds, company lists,
skill taxonomies, and penalty/reward parameters.

Every tunable parameter lives here. Stage modules import from config, never hardcode.
"""

from __future__ import annotations

# =============================================================================
# STAGE 5: Final Scoring Weights (w1–w5, sum to 1.0)
# =============================================================================
SCORING_WEIGHTS: dict[str, float] = {
    "bm25":             0.10,   # w1: sparse keyword relevance
    "dense":            0.20,   # w2: semantic embedding similarity
    "reranker":         0.25,   # w3: cross-encoder quality
    "behavioral":       0.15,   # w4: platform engagement signals
    "feature_engineering": 0.30,  # w5: profile+career+derived features
}

# Sub-weights within feature_engineering (w5), sum to 1.0
FEATURE_SUBWEIGHTS: dict[str, float] = {
    "skill_match":                      0.35,
    "production_systems_experience":    0.25,
    "retrieval_systems_expertise":      0.15,
    "embeddings_and_vectors":           0.10,
    "career_trajectory":                0.10,
    "ranking_evaluation":               0.05,
}

# Sub-weights within behavioral_score (w4), sum to 1.0
BEHAVIORAL_SUBWEIGHTS: dict[str, float] = {
    "recruiter_response_rate":   0.22,
    "open_to_work":              0.15,
    "interview_completion_rate": 0.15,
    "notice_period":             0.15,
    "github_activity":           0.12,
    "recent_activity":           0.10,
    "profile_completeness":      0.07,
    "verification_bonus":        0.04,   # email + phone + linkedin
}

# =============================================================================
# STAGE 4: Penalty Multipliers (applied multiplicatively, stack)
# =============================================================================
PENALTIES: dict[str, float] = {
    "honeypot":              0.00,   # Complete disqualification
    "pure_consulting":       0.25,   # 100% consulting career
    "mostly_consulting":     0.60,   # >60% consulting
    "pure_researcher":       0.40,   # Academic only, no production
    "keyword_stuffer":       0.50,   # >8 expert skills, avg ≤1 endorsement
    "framework_enthusiast":  0.65,   # All frameworks, no systems work
    "cv_speech_only":        0.55,   # No NLP/IR exposure
    "inactive_profile":      0.70,   # Last active >6 months ago
    "very_long_notice":      0.80,   # Notice >90 days
    "low_response_rate":     0.75,   # Recruiter response rate <0.10
}

# Threshold: consulting ratio above which penalties kick in
CONSULTING_RATIO_HARD = 0.90   # pure_consulting
CONSULTING_RATIO_SOFT = 0.60   # mostly_consulting
INACTIVE_DAYS_THRESHOLD = 180  # days since last_active_date
NOTICE_PERIOD_PENALTY_THRESHOLD = 90  # days
NOTICE_PERIOD_SOFT_THRESHOLD = 30     # ideal max
LOW_RESPONSE_RATE_THRESHOLD = 0.10
KEYWORD_STUFFER_MIN_EXPERT_SKILLS = 8
KEYWORD_STUFFER_MAX_AVG_ENDORSEMENTS = 1.5

# =============================================================================
# STAGE 4: Reward Multipliers (multiplicative, cap at MAX_REWARD_MULT)
# =============================================================================
MAX_REWARD_MULTIPLIER = 1.50

REWARDS: dict[str, float] = {
    "retrieval_systems_expert":    1.20,  # retrieval_systems_expertise_score >0.7
    "embeddings_vectors_expert":   1.15,  # embeddings_and_vectors_score >0.7
    "evaluation_framework_expert": 1.10,  # ranking_evaluation_score >0.6
    "product_company_ml":          1.15,  # consulting_ratio <0.2 AND ML exp >3 yrs
    "active_github":               1.08,  # github_activity_score >50
    "high_response_rate":          1.05,  # recruiter_response_rate >0.7
    "open_and_fast":               1.05,  # open_to_work AND notice ≤30
}

REWARD_THRESHOLDS: dict[str, float] = {
    "retrieval_systems_expert":    0.70,
    "embeddings_vectors_expert":   0.70,
    "evaluation_framework_expert": 0.60,
    "active_github":               50.0,  # raw score
    "high_response_rate":          0.70,
}

# =============================================================================
# STAGE 2 & 3: Company Classification Lists
# =============================================================================
CONSULTING_COMPANIES: set[str] = {
    # Tier-1 Indian IT services (explicit JD disqualifiers)
    "tcs", "tata consultancy services",
    "infosys",
    "wipro",
    "accenture",
    "cognizant", "cognizant technology solutions",
    "capgemini",
    "hcl", "hcl technologies",
    "tech mahindra",
    "mphasis",
    "lti", "larsen & toubro infotech", "ltimindtree",
    "hexaware",
    "niit technologies",
    "zensar",
    "persistent systems",
    "mindtree",    # now merged with LTI but still IT services
    # Global consulting
    "ibm global services", "ibm consulting",
    "deloitte",
    "kpmg",
    "ey", "ernst & young",
    "pwc", "pricewaterhousecoopers",
    "booz allen",
    "mckinsey",
    "bcg", "boston consulting group",
    "bain",
}

PRODUCT_COMPANY_SIGNALS: set[str] = {
    # Well-known product companies (non-exhaustive signals)
    "google", "meta", "facebook", "amazon", "microsoft", "apple",
    "netflix", "uber", "airbnb", "stripe", "openai", "anthropic",
    "cohere", "hugging face", "databricks", "snowflake",
    "flipkart", "zomato", "swiggy", "meesho", "cred", "razorpay",
    "paytm", "ola", "byju", "unacademy", "phonepe", "nykaa",
    "linkedin", "twitter", "x", "github", "gitlab",
}

# =============================================================================
# STAGE 1 & 3: Skill Taxonomies
# =============================================================================

# Required skills — direct JD requirements
REQUIRED_SKILLS: list[str] = [
    # Embeddings / retrieval models
    "embeddings", "sentence-transformers", "sentence transformers",
    "bge", "e5", "openai embeddings", "text embeddings",
    "semantic search", "dense retrieval",

    # Vector databases / hybrid search
    "faiss", "pinecone", "weaviate", "qdrant", "milvus",
    "opensearch", "elasticsearch", "vector database", "vector db",
    "hybrid search", "approximate nearest neighbor", "ann",

    # Ranking / evaluation
    "ndcg", "mrr", "map", "ranking", "reranking", "cross-encoder",
    "learning to rank", "ltr", "lambdarank", "evaluation framework",
    "a/b testing", "offline evaluation", "information retrieval",

    # Core ML
    "python", "pytorch", "machine learning", "deep learning",
    "nlp", "natural language processing",
]

# Preferred / nice-to-have skills
PREFERRED_SKILLS: list[str] = [
    "lora", "qlora", "peft", "fine-tuning", "fine tuning",
    "xgboost", "lightgbm", "gradient boosting",
    "recommendation system", "recommender", "collaborative filtering",
    "distributed systems", "kafka", "spark", "airflow",
    "mlops", "mlflow", "weights & biases", "wandb",
    "open source", "github",
    "rag", "retrieval augmented generation",
    "transformers", "bert", "roberta", "t5",
    "langchain", "llamaindex",  # acceptable if combined with other depth
]

# Skills that are neutral or indicate wrong domain without other signals
CV_SPEECH_ONLY_SKILLS: set[str] = {
    "image classification", "object detection", "computer vision", "opencv",
    "yolo", "segmentation", "cnn", "resnet", "vgg",
    "speech recognition", "tts", "text-to-speech", "asr", "whisper",
    "audio processing", "waveform", "spectrogram",
    "robotics", "ros", "slam",
    "photoshop", "figma", "illustrator",  # design tools — wrong domain
}

# Retrieval & vector skill names for exact matching
RETRIEVAL_SKILL_NAMES: set[str] = {
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "chroma", "chromadb",
    "opensearch", "elasticsearch", "solr", "vespa",
    "hybrid search", "bm25", "tfidf", "sparse retrieval", "dense retrieval",
    "vector database", "vector db", "ann", "hnsw",
    "information retrieval", "search", "semantic search",
}

EMBEDDING_SKILL_NAMES: set[str] = {
    "embeddings", "sentence transformers", "sentence-transformers",
    "bge", "e5", "gte", "text embeddings", "word2vec", "glove", "fasttext",
    "sbert", "contrastive learning", "dense embeddings",
    "openai embeddings", "ada", "cohere embeddings",
}

RANKING_EVAL_SKILL_NAMES: set[str] = {
    "ndcg", "mrr", "map", "precision@k", "recall@k",
    "ranking", "reranking", "learning to rank", "ltr",
    "lambdarank", "listnet", "ranknet",
    "a/b testing", "online evaluation", "offline evaluation",
    "evaluation framework", "cross-encoder",
}

PRODUCTION_KEYWORDS: list[str] = [
    "deployed", "production", "serving", "api", "real users", "latency",
    "scaling", "sla", "monitoring", "inference", "throughput",
    "microservice", "docker", "kubernetes", "k8s",
    "at scale", "million", "billion", "real-time",
]

RESEARCH_KEYWORDS: list[str] = [
    "phd", "thesis", "dissertation", "paper", "publication", "arxiv",
    "conference", "workshop", "iclr", "neurips", "icml", "acl", "emnlp",
    "research lab", "research scientist", "postdoc",
    "academic", "university", "faculty",
]

# =============================================================================
# STAGE 3: Education Tier Mapping
# =============================================================================
EDUCATION_TIER_SCORES: dict[str, float] = {
    "tier_1": 1.00,
    "tier_2": 0.80,
    "tier_3": 0.55,
    "tier_4": 0.30,
    "unknown": 0.40,
}

RELEVANT_FIELDS_OF_STUDY: dict[str, float] = {
    # High relevance
    "computer science": 1.00,
    "machine learning": 1.00,
    "artificial intelligence": 1.00,
    "data science": 0.95,
    "information technology": 0.85,
    "information retrieval": 1.00,
    "statistics": 0.85,
    "mathematics": 0.80,
    # Medium relevance
    "electronics": 0.60,
    "electrical engineering": 0.60,
    "software engineering": 0.90,
    # Low relevance
    "mechanical engineering": 0.30,
    "civil engineering": 0.20,
    "chemical engineering": 0.20,
    "accounting": 0.10,
    "marketing": 0.10,
    "finance": 0.15,
}

# =============================================================================
# STAGE 2: Retrieval Configuration
# =============================================================================
BM25_TOP_K = 2000          # Candidates returned by BM25
DENSE_TOP_K = 2000         # Candidates returned by dense retrieval
RETRIEVAL_FINAL_TOP_K = 1000   # After RRF fusion
RERANKER_TOP_K = 200       # Candidates fed to cross-encoder

RRF_K = 60                 # Standard RRF constant

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
EMBEDDING_BATCH_SIZE = 256
RERANKER_BATCH_SIZE = 8
EMBEDDING_MAX_LENGTH = 512

# =============================================================================
# STAGE 3: Derived Feature Thresholds
# =============================================================================
MIN_PRODUCTION_ML_MONTHS = 36  # 3 years of ML at product companies = strong signal
MIN_RETRIEVAL_KEYWORDS_FOR_EXPERT = 3  # keywords to be considered "expert"

# =============================================================================
# Misc
# =============================================================================
REFERENCE_DATE = "2026-06-17"  # Today's date for activity scoring
TOP_N_OUTPUT = 100             # Submission requires exactly 100

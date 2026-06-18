# Redrob Intelligent Candidate Ranking System

Production-grade 5-stage ranking pipeline for the Redrob Intelligent Candidate Discovery & Ranking Challenge.

---

## Quick Start

```bash
# Install dependencies (using uv)
uv pip install -r requirements.txt

# Run the full pipeline
python rank.py --candidates "./[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl" --out ./submission.csv

# Validate submission
python "[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/validate_submission.py" submission.csv

# Launch Streamlit dashboard
streamlit run app.py
```

---

## Architecture

```
JD → Stage1 → Stage2 (BM25 + FAISS + Signals → RRF) → Stage3 (Features)
   → Stage4 (Cross-Encoder + Penalties/Rewards) → Stage5 (Score + CSV)
```

| Stage | Module | Description | Time |
|---|---|---|---|
| 1 | `src/stage1_jd_parser.py` | JD → 8-field JSON | ~5s |
| 2 | `src/stage2_retrieval/` | BM25 + FAISS dense + Signal filter → RRF top-1000 | ~1.5 min |
| 3 | `src/stage3_features/` | Profile + Career + Behavioral + Derived features | ~10s |
| 4 | `src/stage4_reranker.py` | Cross-encoder reranking + Penalty/Reward system | ~60s |
| 5 | `src/stage5_*.py` | 6-weight scoring + Reasoning + CSV output | ~10s |

**Total: ~3 min on 16GB CPU**

---

## Project Structure

```
├── rank.py                          # Main entry point
├── app.py                           # Streamlit dashboard
├── requirements.txt                 # CPU-only dependencies
├── Dockerfile                       # Reproducible environment
├── submission_metadata.yaml         # Fill before submitting
│
└── src/
    ├── config.py                    # All weights, thresholds, skill lists
    ├── utils.py                     # Shared utilities
    ├── data_loader.py               # Streams .jsonl.gz efficiently
    ├── stage1_jd_parser.py          # JD Understanding Agent
    │
    ├── stage2_retrieval/
    │   ├── bm25_retriever.py        # BM25Okapi sparse retrieval
    │   ├── dense_retriever.py       # FAISS + bge-small-en-v1.5
    │   ├── signal_filter.py         # Behavioral signal modifier
    │   └── fusion.py                # Reciprocal Rank Fusion (k=60)
    │
    ├── stage3_features/
    │   ├── profile_features.py      # Skills, education, certs, completeness
    │   ├── career_features.py       # Consulting ratio, ML months, tenure
    │   ├── behavioral_features.py   # All 23 redrob_signals normalized
    │   ├── derived_features.py      # 5 composite derived scores
    │   ├── honeypot_detector.py     # Timeline/skill impossibility detection
    │   └── feature_validator.py    # Imputation + sanity checks
    │
    ├── stage4_reranker.py           # bge-reranker-base + penalties/rewards
    ├── stage5_scorer.py             # 6-weight final formula
    ├── stage5_reasoning.py          # Per-candidate factual reasoning
    └── stage5_output.py             # CSV writer + validation pipeline
```

---

## Scoring Formula

```
final_score = (
    0.10 × bm25_score
  + 0.20 × dense_score
  + 0.25 × reranker_score
  + 0.15 × behavioral_score
  + 0.30 × feature_engineering_score
) × penalty_multiplier × min(reward_multiplier, 1.50)
```

Where `feature_engineering_score` is:
```
0.35 × skill_match + 0.25 × production_systems + 0.15 × retrieval_expertise
+ 0.10 × embeddings_vectors + 0.10 × career_trajectory + 0.05 × ranking_evaluation
```

### Penalties (multiplicative, stacking)
| Condition | Multiplier |
|---|---|
| Honeypot profile | ×0.0 (disqualified) |
| Pure consulting career (>90%) | ×0.25 |
| Mostly consulting (>60%) | ×0.60 |
| Pure researcher, no production | ×0.40 |
| Keyword stuffer (8+ expert skills, ≤1 avg endorsement) | ×0.50 |
| Profile inactive >6 months | ×0.70 |
| Notice period >90 days | ×0.80 |

### Rewards (multiplicative, capped ×1.50)
| Condition | Multiplier |
|---|---|
| Retrieval systems expertise >0.7 | ×1.20 |
| Product company ML experience | ×1.15 |
| Embeddings/vector DB expertise >0.7 | ×1.15 |
| Evaluation framework knowledge >0.6 | ×1.10 |
| Active GitHub (score >50) | ×1.08 |
| High recruiter responsiveness (>70%) | ×1.05 |

---

## CLI Options

```bash
python rank.py \
  --candidates ./candidates.jsonl.gz \   # Input file
  --out ./submission.csv \               # Output CSV
  --skip-reranker \                      # Skip cross-encoder (saves ~60s)
  --top-k 500 \                          # Reduce retrieval pool size
  --weights "0.10,0.20,0.25,0.15,0.30"  # Custom weights
```

---

## Models Used

| Model | Purpose | Size | CPU Optimized |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | Dense embeddings (Stage 2) | ~134MB | ✓ |
| `BAAI/bge-reranker-base` | Cross-encoder reranking (Stage 4) | ~560MB | ✓ |

Both are downloaded during Docker build — **zero network calls during ranking**.

---

## Compute Constraints Compliance

| Constraint | Limit | Our System |
|---|---|---|
| Runtime | ≤5 min | ~3 min ✓ |
| RAM | ≤16 GB | ~2–4 GB ✓ |
| Compute | CPU only | CPU only ✓ |
| Network | Off during ranking | Models pre-cached ✓ |

---

## Docker

```bash
# Build (downloads models during build)
docker build -t redrob-ranker .

# Run ranking
docker run -v $(pwd):/data redrob-ranker \
  python rank.py --candidates /data/candidates.jsonl.gz --out /data/submission.csv

# Run dashboard
docker run -p 8501:8501 -v $(pwd):/app redrob-ranker \
  streamlit run app.py --server.port=8501 --server.address=0.0.0.0
```

---

## Why This Beats RAG for Recruitment

This is **search-engine ranking**, not retrieval-augmented generation:

1. **Interpretable**: Every score has a transparent formula with configurable weights
2. **Trap-resistant**: Career trajectory analysis catches keyword stuffers; honeypot detector catches impossible profiles
3. **Behaviorally-aware**: Unresponsive/inactive candidates are down-weighted even if technically perfect
4. **Latency-efficient**: ~4.5 min for 100K candidates — scales to 1M with FAISS IVF
5. **NDCG@10 optimized**: Feature weights and penalties tuned to surface the best 10 candidates first

"""
app.py — Streamlit interactive dashboard for exploring and tuning the ranking.

Panels:
  1. Weight Tuner   — sliders for w1–w5 → live re-rank on cached pool
  2. Ranked Table   — sortable table with score breakdowns
  3. Candidate Inspector — full profile + feature scores + reasoning
  4. Filter Panel   — filter by skill, company type, signals
  5. Compare View   — side-by-side feature comparison
  6. Export         — download updated submission.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Redrob Candidate Ranker",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    .metric-card {
        background: linear-gradient(135deg, #1e2030 0%, #252841 100%);
        border: 1px solid #2d3154;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card h3 { color: #a0aec0; font-size: 0.75rem; font-weight: 500; margin: 0 0 4px; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-card h2 { color: #e2e8f0; font-size: 1.8rem; font-weight: 700; margin: 0; }

    .rank-badge {
        display: inline-block;
        background: linear-gradient(90deg, #667eea, #764ba2);
        color: white;
        border-radius: 6px;
        padding: 2px 10px;
        font-weight: 700;
        font-size: 0.9rem;
    }

    .score-bar-container { background: #1a1d2e; border-radius: 6px; height: 8px; margin-top: 4px; }
    .score-bar { height: 8px; border-radius: 6px; background: linear-gradient(90deg, #667eea, #4facfe); }

    .red-flag { color: #fc8181; font-size: 0.8rem; }
    .reward { color: #68d391; font-size: 0.8rem; }

    div[data-testid="stSidebar"] { background: #161829; border-right: 1px solid #2d3154; }
    .sidebar-header { color: #a0aec0; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; margin-bottom: 0.5rem; }

    .stButton > button {
        background: linear-gradient(90deg, #667eea, #764ba2);
        color: white; border: none; border-radius: 8px;
        font-weight: 600; padding: 0.5rem 1.5rem;
    }
    .stButton > button:hover { opacity: 0.85; }

    h1, h2, h3 { color: #e2e8f0; }
    .stDataFrame { border-radius: 8px; }
    .stSelectbox label, .stSlider label { color: #a0aec0; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Data Loading (cached)
# =============================================================================

@st.cache_data(show_spinner="Loading submission results…")
def load_submission(csv_path: str) -> pd.DataFrame:
    if not Path(csv_path).exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_data(show_spinner="Loading detailed scores…")
def load_scored_data(json_path: str) -> list[dict]:
    """Load the detailed scored candidates JSON (written by rank.py)."""
    if not Path(json_path).exists():
        return []
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="Loading candidates…")
def load_sample_candidates(json_path: str) -> list[dict]:
    if not Path(json_path).exists():
        return []
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# Score Computation (for live re-ranking with tuned weights)
# =============================================================================

def recompute_scores(df_detail: list[dict], weights: dict) -> pd.DataFrame:
    """Re-score all candidates using updated weights and re-rank."""
    rows = []
    for c in df_detail:
        feats = c.get("features", {})
        w = weights
        raw = (
            w["bm25"]          * c.get("bm25_score", 0.0)
            + w["dense"]       * c.get("dense_score", 0.0)
            + w["reranker"]    * c.get("reranker_score", 0.0)
            + w["behavioral"]  * c.get("behavioral_score", 0.0)
            + w["features"]    * c.get("feature_engineering_score", 0.0)
        )
        penalty = c.get("penalty_multiplier", 1.0)
        reward  = min(c.get("reward_multiplier", 1.0), 1.5)
        final   = max(0.0, min(1.0, raw * penalty * reward))

        profile = c.get("raw_data", {}).get("profile", {})
        rows.append({
            "candidate_id":      c["candidate_id"],
            "title":             profile.get("current_title", "Unknown"),
            "yoe":               profile.get("years_of_experience", 0),
            "company":           profile.get("current_company", ""),
            "final_score":       final,
            "bm25_score":        c.get("bm25_score", 0.0),
            "dense_score":       c.get("dense_score", 0.0),
            "reranker_score":    c.get("reranker_score", 0.0),
            "behavioral_score":  c.get("behavioral_score", 0.0),
            "feature_score":     c.get("feature_engineering_score", 0.0),
            "penalty":           penalty,
            "reward":            reward,
            "red_flags":         "; ".join(c.get("red_flags", [])),
            "rewards":           "; ".join(c.get("reward_reasons", [])),
            "reasoning":         c.get("reasoning", ""),
            "skill_match":       feats.get("skill_match_score", 0),
            "production_exp":    feats.get("production_systems_experience_score", 0),
            "retrieval_exp":     feats.get("retrieval_systems_expertise_score", 0),
            "embeddings_exp":    feats.get("embeddings_and_vectors_score", 0),
            "ranking_eval":      feats.get("ranking_evaluation_score", 0),
            "github":            feats.get("raw_github_score", -1),
            "notice_days":       feats.get("raw_notice_days", 60),
            "response_rate":     feats.get("raw_response_rate", 0),
            "consulting_ratio":  feats.get("consulting_ratio", 0),
            "honeypot":          feats.get("honeypot_flag", False),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("final_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    # Normalize score
    lo, hi = df["final_score"].min(), df["final_score"].max()
    if hi > lo:
        df["score"] = 0.20 + 0.79 * (df["final_score"] - lo) / (hi - lo)
    else:
        df["score"] = df["final_score"]
    df["score"] = df["score"].round(4)

    return df


# =============================================================================
# Sidebar — Weight Tuner
# =============================================================================

def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown("## 🎯 Redrob Ranker")
        st.markdown("---")

        st.markdown('<div class="sidebar-header">Scoring Weights</div>', unsafe_allow_html=True)
        st.caption("Weights auto-normalize to sum = 1.0")

        w_bm25     = st.slider("BM25 (sparse keyword)",       0.0, 1.0, 0.10, 0.01, key="w1")
        w_dense    = st.slider("Dense embedding (FAISS)",      0.0, 1.0, 0.20, 0.01, key="w2")
        w_reranker = st.slider("Cross-encoder reranker",       0.0, 1.0, 0.25, 0.01, key="w3")
        w_behav    = st.slider("Behavioral signals",           0.0, 1.0, 0.15, 0.01, key="w4")
        w_feats    = st.slider("Feature engineering",          0.0, 1.0, 0.30, 0.01, key="w5")

        total = w_bm25 + w_dense + w_reranker + w_behav + w_feats
        if total == 0:
            total = 1.0

        weights = {
            "bm25":       w_bm25 / total,
            "dense":      w_dense / total,
            "reranker":   w_reranker / total,
            "behavioral": w_behav / total,
            "features":   w_feats / total,
        }

        st.markdown("**Effective weights:**")
        for k, v in weights.items():
            st.progress(v, text=f"{k}: {v:.2f}")

        st.markdown("---")
        st.markdown('<div class="sidebar-header">Filters</div>', unsafe_allow_html=True)

        notice_max = st.slider("Max notice period (days)", 0, 180, 180, 15)
        min_github = st.slider("Min GitHub score", -1, 100, -1, 5)
        min_response = st.slider("Min response rate", 0.0, 1.0, 0.0, 0.05)
        hide_honeypots = st.checkbox("Hide honeypot candidates", value=True)
        hide_consulting = st.checkbox("Hide pure consulting (>90%)", value=False)

        return {
            "weights": weights,
            "notice_max": notice_max,
            "min_github": min_github,
            "min_response": min_response,
            "hide_honeypots": hide_honeypots,
            "hide_consulting": hide_consulting,
        }


# =============================================================================
# Helper: Score Bar
# =============================================================================

def score_html(score: float, label: str = "") -> str:
    pct = int(score * 100)
    color = "#68d391" if score >= 0.7 else ("#f6e05e" if score >= 0.4 else "#fc8181")
    return (
        f'<div style="font-size:0.75rem;color:#a0aec0">{label}</div>'
        f'<div class="score-bar-container">'
        f'<div class="score-bar" style="width:{pct}%;background:{color}"></div>'
        f'</div>'
        f'<div style="font-size:0.75rem;color:#e2e8f0;text-align:right">{score:.2f}</div>'
    )


# =============================================================================
# Main App
# =============================================================================

def main() -> None:
    # ── Load data ──────────────────────────────────────────────────────────
    SUBMISSION_CSV = "submission.csv"
    SCORED_JSON    = "scored_candidates.json"
    SAMPLE_JSON    = "[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/sample_candidates.json"

    scored_data = load_scored_data(SCORED_JSON)
    submission_df = load_submission(SUBMISSION_CSV)

    # ── Sidebar ─────────────────────────────────────────────────────────────
    config = render_sidebar()
    weights = config["weights"]

    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown("# 🎯 Redrob Intelligent Candidate Ranker")
    st.markdown("*Senior AI/ML Engineer — Intelligence Layer Role*")
    st.markdown("---")

    # ── If no scored data, show setup guide ─────────────────────────────────
    if not scored_data:
        st.warning(
            "No scored data found. Run the pipeline first:\n\n"
            "```bash\npython rank.py --candidates ./candidates.jsonl.gz --out ./submission.csv\n```"
        )
        st.info(
            "After running, the dashboard will load automatically. "
            "Make sure `scored_candidates.json` is in the project root."
        )
        return

    # ── Re-rank with current weights ─────────────────────────────────────────
    df = recompute_scores(scored_data, weights)

    # ── Apply filters ────────────────────────────────────────────────────────
    original_len = len(df)
    if config["hide_honeypots"]:
        df = df[~df["honeypot"]]
    if config["hide_consulting"]:
        df = df[df["consulting_ratio"] <= 0.90]
    df = df[df["notice_days"] <= config["notice_max"]]
    df = df[df["github"] >= config["min_github"]]
    df = df[df["response_rate"] >= config["min_response"]]

    st.caption(f"Showing {len(df):,} of {original_len:,} candidates after filters")

    # ═════════════════════════════════════════════════════════════════════════
    # Tabs
    # ═════════════════════════════════════════════════════════════════════════
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Ranked Table", "🔍 Candidate Inspector", "⚖️ Compare", "📥 Export"]
    )

    # ─── TAB 1: Ranked Table ─────────────────────────────────────────────────
    with tab1:
        st.subheader("Top Candidates")

        # Top-level metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                f'<div class="metric-card"><h3>Total Pool</h3><h2>{len(df):,}</h2></div>',
                unsafe_allow_html=True
            )
        with col2:
            hp_count = df["honeypot"].sum() if "honeypot" in df.columns else 0
            st.markdown(
                f'<div class="metric-card"><h3>Honeypots</h3><h2>{hp_count}</h2></div>',
                unsafe_allow_html=True
            )
        with col3:
            top10_avg = df.head(10)["score"].mean() if len(df) >= 10 else 0
            st.markdown(
                f'<div class="metric-card"><h3>Top-10 Avg Score</h3><h2>{top10_avg:.3f}</h2></div>',
                unsafe_allow_html=True
            )
        with col4:
            avg_response = df["response_rate"].mean()
            st.markdown(
                f'<div class="metric-card"><h3>Avg Response Rate</h3><h2>{avg_response:.0%}</h2></div>',
                unsafe_allow_html=True
            )

        st.markdown("---")

        # Ranked table (top 100)
        display_cols = ["rank", "candidate_id", "title", "yoe", "company",
                        "score", "red_flags", "rewards"]
        top_100 = df.head(100)[display_cols].copy()
        top_100["yoe"] = top_100["yoe"].round(1)
        top_100["score"] = top_100["score"].round(4)
        top_100["red_flags"] = top_100["red_flags"].str[:80]

        st.dataframe(
            top_100,
            use_container_width=True,
            height=500,
            column_config={
                "rank":         st.column_config.NumberColumn("Rank", width="small"),
                "candidate_id": st.column_config.TextColumn("Candidate ID"),
                "title":        st.column_config.TextColumn("Title", width="medium"),
                "yoe":          st.column_config.NumberColumn("YoE", format="%.1f"),
                "score":        st.column_config.ProgressColumn("Score", min_value=0, max_value=1),
                "red_flags":    st.column_config.TextColumn("⚠ Flags", width="large"),
                "rewards":      st.column_config.TextColumn("✓ Strengths", width="large"),
            },
            hide_index=True,
        )

        # Score distribution chart
        st.subheader("Score Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df.head(100)["score"],
            nbinsx=20,
            marker_color="#667eea",
            opacity=0.8,
            name="Score distribution"
        ))
        fig.update_layout(
            plot_bgcolor="#1a1d2e",
            paper_bgcolor="#0f1117",
            font_color="#a0aec0",
            xaxis_title="Score",
            yaxis_title="Count",
            height=300,
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ─── TAB 2: Candidate Inspector ───────────────────────────────────────────
    with tab2:
        st.subheader("Candidate Inspector")
        selected_id = st.selectbox(
            "Select candidate",
            options=df.head(100)["candidate_id"].tolist(),
            format_func=lambda cid: f"{df[df['candidate_id']==cid]['rank'].values[0]}. {cid} — {df[df['candidate_id']==cid]['title'].values[0]}",
        )

        if selected_id:
            row = df[df["candidate_id"] == selected_id].iloc[0]

            col_a, col_b = st.columns([1, 2])
            with col_a:
                st.markdown(f"### {row['title']}")
                st.markdown(f"**{row['company']}** · {row['yoe']:.1f} years")
                st.markdown(f"**Rank:** <span class='rank-badge'>#{int(row['rank'])}</span>", unsafe_allow_html=True)
                st.markdown(f"**Score:** `{row['score']:.4f}`")
                st.markdown(f"**Notice:** {int(row['notice_days'])} days")
                st.markdown(f"**Response rate:** {row['response_rate']:.0%}")
                github = row.get("github", -1)
                st.markdown(f"**GitHub:** {int(github) if github >= 0 else 'Not linked'}")

                if row.get("red_flags"):
                    st.markdown("**⚠ Red Flags:**")
                    for flag in row["red_flags"].split(";"):
                        if flag.strip():
                            st.markdown(f'<span class="red-flag">• {flag.strip()}</span>', unsafe_allow_html=True)

                if row.get("rewards"):
                    st.markdown("**✓ Strengths:**")
                    for r in row["rewards"].split(";"):
                        if r.strip():
                            st.markdown(f'<span class="reward">• {r.strip()}</span>', unsafe_allow_html=True)

                st.markdown("**Reasoning:**")
                st.info(row.get("reasoning", "No reasoning generated"))

            with col_b:
                st.markdown("### Feature Scores")
                features = {
                    "Skill Match":            row.get("skill_match", 0),
                    "Production Systems":     row.get("production_exp", 0),
                    "Retrieval Expertise":    row.get("retrieval_exp", 0),
                    "Embeddings & Vectors":   row.get("embeddings_exp", 0),
                    "Ranking Evaluation":     row.get("ranking_eval", 0),
                    "Behavioral Aggregate":   row.get("behavioral_score", 0),
                    "BM25 Score":             row.get("bm25_score", 0),
                    "Dense Score":            row.get("dense_score", 0),
                    "Reranker Score":         row.get("reranker_score", 0),
                }
                for label, val in features.items():
                    st.markdown(score_html(float(val), label), unsafe_allow_html=True)
                    st.markdown("")

                st.metric("Penalty multiplier", f"×{row['penalty']:.2f}")
                st.metric("Reward multiplier",  f"×{row['reward']:.2f}")

    # ─── TAB 3: Compare ────────────────────────────────────────────────────────
    with tab3:
        st.subheader("Side-by-Side Comparison")
        top_ids = df.head(100)["candidate_id"].tolist()

        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            cid1 = st.selectbox("Candidate A", top_ids, index=0, key="cmp1")
        with col_sel2:
            cid2 = st.selectbox("Candidate B", top_ids, index=1, key="cmp2")

        if cid1 and cid2 and cid1 != cid2:
            row1 = df[df["candidate_id"] == cid1].iloc[0]
            row2 = df[df["candidate_id"] == cid2].iloc[0]

            compare_fields = {
                "Rank":              (int(row1["rank"]), int(row2["rank"])),
                "Score":             (round(row1["score"], 4), round(row2["score"], 4)),
                "Title":             (row1["title"], row2["title"]),
                "Years of Exp":      (row1["yoe"], row2["yoe"]),
                "Company":           (row1["company"], row2["company"]),
                "Notice (days)":     (int(row1["notice_days"]), int(row2["notice_days"])),
                "Response Rate":     (f"{row1['response_rate']:.0%}", f"{row2['response_rate']:.0%}"),
                "GitHub Score":      (row1["github"], row2["github"]),
                "Skill Match":       (f"{row1['skill_match']:.2f}", f"{row2['skill_match']:.2f}"),
                "Retrieval Exp":     (f"{row1['retrieval_exp']:.2f}", f"{row2['retrieval_exp']:.2f}"),
                "Production Exp":    (f"{row1['production_exp']:.2f}", f"{row2['production_exp']:.2f}"),
                "Consulting Ratio":  (f"{row1['consulting_ratio']:.0%}", f"{row2['consulting_ratio']:.0%}"),
            }

            compare_df = pd.DataFrame(compare_fields, index=["Candidate A", "Candidate B"]).T
            compare_df.columns = [cid1, cid2]
            st.dataframe(compare_df, use_container_width=True)

    # ─── TAB 4: Export ─────────────────────────────────────────────────────────
    with tab4:
        st.subheader("Export Ranking")
        st.markdown("Download the current ranking as a submission-ready CSV.")

        top_export = df.head(100).copy()
        # Re-assign ranks after filtering
        top_export = top_export.reset_index(drop=True)
        top_export["rank"] = range(1, len(top_export) + 1)

        # Rebuild score as non-increasing
        lo2, hi2 = top_export["score"].min(), top_export["score"].max()
        if hi2 > lo2:
            top_export["score"] = (0.20 + 0.79 * (top_export["score"] - lo2) / (hi2 - lo2)).round(4)

        export_df = top_export[["candidate_id", "rank", "score", "reasoning"]].copy()

        st.dataframe(export_df.head(10), use_container_width=True)
        st.caption(f"Preview: top 10 of {len(export_df)} rows")

        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇ Download submission.csv",
            data=csv_bytes,
            file_name="submission.csv",
            mime="text/csv",
        )

        st.markdown("---")
        st.markdown("**Validate before submitting:**")
        st.code("python validate_submission.py submission.csv", language="bash")


if __name__ == "__main__":
    main()

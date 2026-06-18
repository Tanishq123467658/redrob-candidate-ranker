FROM python:3.11-slim

# ── Metadata ──────────────────────────────────────────────────────────────────
LABEL maintainer="redrob-hackathon"
LABEL description="Redrob Intelligent Candidate Ranking System — CPU only"

# ── System dependencies ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies ────────────────────────────────────────────────
# Copy requirements first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Pre-download models during build (so ranking runs offline) ────────────────
# This ensures no network calls during ranking (constraint compliance)
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
print('Embedding model downloaded')"

RUN python -c "\
from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
AutoTokenizer.from_pretrained('BAAI/bge-reranker-base'); \
AutoModelForSequenceClassification.from_pretrained('BAAI/bge-reranker-base'); \
print('Reranker model downloaded')"

# ── Copy project code ──────────────────────────────────────────────────────────
COPY src/ ./src/
COPY rank.py .
COPY app.py .

# ── Default command: run the ranker ───────────────────────────────────────────
# Override with: docker run ... python rank.py --candidates /data/candidates.jsonl.gz
CMD ["python", "rank.py", \
     "--candidates", "/data/candidates.jsonl.gz", \
     "--out", "/data/submission.csv"]

# ── Expose Streamlit port (for demo) ─────────────────────────────────────────
EXPOSE 8501

# ── Usage Examples ─────────────────────────────────────────────────────────────
# Run ranker:
#   docker run -v $(pwd)/data:/data redrob-ranker
#   docker run -v $(pwd):/data redrob-ranker python rank.py --candidates /data/candidates.jsonl.gz
#
# Run Streamlit demo:
#   docker run -p 8501:8501 -v $(pwd):/app redrob-ranker \
#     streamlit run app.py --server.port=8501 --server.address=0.0.0.0

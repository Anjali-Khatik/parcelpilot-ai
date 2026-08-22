FROM python:3.11-slim AS builder

WORKDIR /build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Some scientific/vector packages may need native build tools when wheels are
# unavailable for the target platform. Keep them out of the final image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip wheel --wheel-dir /wheels -r requirements.txt


FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    GROQ_MODEL=openai/gpt-oss-20b \
    EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 \
    CHROMA_PERSIST_DIR=/app/data/vector_db \
    PARCELPILOT_EXCEL_PATH=/app/data/ParcelPilot_Assessment_Data.xlsx \
    PARCELPILOT_DOCUMENT_DIR=/app/data/documents \
    DUCKDB_PATH=/app/data/parcelpilot.duckdb \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system parcelpilot \
    && useradd --system --gid parcelpilot --home-dir /app parcelpilot

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN python -m pip install --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

# Copy application assets only. Assessment data is intentionally mounted or
# copied by the deployment environment, not baked into the image by default.
COPY app ./app
COPY scripts ./scripts
COPY docs ./docs
COPY README.md LICENSE .env.example ./

RUN mkdir -p data/documents data/vector_db \
    .cache/huggingface .cache/sentence-transformers .streamlit \
    && chown -R parcelpilot:parcelpilot /app

USER parcelpilot

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]

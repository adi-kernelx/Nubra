FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml ./
COPY src/ ./src/

RUN pip install --upgrade pip \
    && pip install . \
    && python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warmup'])); list(TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2').rerank('warmup', ['doc']))"

FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache \
    HF_HUB_OFFLINE=1

RUN groupadd --system planner && useradd --system --gid planner --create-home planner

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/fastembed_cache /opt/fastembed_cache

COPY src/ ./src/
COPY config/ ./config/
COPY prompts/ ./prompts/
COPY data/processed/ ./data/processed/
COPY data/index/ ./data/index/
COPY data/raw/*.pdf ./data/raw/
COPY data/converted/ ./data/converted/
COPY eval/ ./eval/

RUN mkdir -p /app/reports /app/data/cache \
    && chown -R planner:planner /app /opt/fastembed_cache

USER planner

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).read()"

CMD ["planner", "serve"]

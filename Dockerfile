FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    CHECKPOINTER_BACKEND=sqlite \
    EMBEDDING_BACKEND=auto \
    PORT=7860

RUN useradd -m -u 1000 user

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && python -m sprints_orchestrator.db_setup \
    && chown -R user:user /app

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=3)"

CMD ["sh", "-c", "uvicorn sprints_orchestrator.api:app --host 0.0.0.0 --port ${PORT:-7860}"]

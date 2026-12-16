FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RAG_DOCS_DIR=/app/base_conhecimento \
    RAG_DB_PATH=/data/chatbot.db

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . && useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data

COPY base_conhecimento ./base_conhecimento
COPY avaliacao ./avaliacao

USER app
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "chatbot_rag.main:app", "--host", "0.0.0.0", "--port", "8000"]

# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANNEX_DATA_DIR=/data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip setuptools \
    && pip install --no-cache-dir ".[server,cli]" \
    && useradd --create-home --uid 10001 annex \
    && mkdir -p /data && chown -R annex:annex /data /app

USER annex
VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health').status==200 else 1)"

# Set ANNEX_API_KEY (docker run -e ANNEX_API_KEY=...): without it the server serves only
# loopback clients, and requests through the published port come from the bridge address.
CMD ["uvicorn", "annex.server.app:create_default_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8080"]

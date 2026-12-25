# syntax=docker/dockerfile:1

# Stage 1 builds the optional native kernel as a stable-ABI wheel (one wheel for Python 3.10 and newer).
FROM rust:1-slim-bookworm AS kernel
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/m \
    && /opt/m/bin/pip install --no-cache-dir "maturin>=1.9.4,<2"
COPY kernel /kernel
RUN /opt/m/bin/maturin build --release -m /kernel/Cargo.toml -o /wheels

FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANNEX_DATA_DIR=/data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples
COPY tools ./tools
COPY --from=kernel /wheels /wheels

RUN pip install --no-cache-dir --upgrade pip setuptools \
    && pip install --no-cache-dir ".[server,cli]" /wheels/*.whl \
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

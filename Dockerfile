# ── Build stage ───────────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build tools
RUN pip install --upgrade pip hatchling

# Copy project definition and source
COPY pyproject.toml README.md ./
COPY navigator/ ./navigator/

# Build the wheel
RUN pip wheel --no-deps --wheel-dir /wheels .


# ── Runtime stage ─────────────────────────────────────────────────────────────
FROM python:3.12-slim

# Non-root user for security
RUN groupadd --gid 1001 navigator && \
    useradd --uid 1001 --gid navigator --no-create-home navigator

WORKDIR /app

# Install runtime dependencies from wheel
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

# Copy pre-built search index (bundled for offline use)
COPY data/ ./data/

# Copy keys directory structure (actual key is mounted at runtime)
RUN mkdir -p /app/keys

# Drop privileges
USER navigator

# ── Configuration ─────────────────────────────────────────────────────────────
# All settings can be overridden via environment variables.
# Required:
#   OPENAI_API_KEY          — OpenAI API key
#   JWT_PUBLIC_KEY_PATH     — path to the RS256 public key PEM file
#                             (default: /app/keys/jwt_public_key.pem)
# Optional (with defaults):
#   OPENAI_MODEL            — model name (default: gpt-4o-mini)
#   CORS_ORIGINS            — comma-separated list (default: http://localhost:3000)
#   HOST                    — bind address (default: 0.0.0.0)
#   PORT                    — listen port (default: 8001)
#   LOG_LEVEL               — uvicorn log level (default: info)

ENV JWT_PUBLIC_KEY_PATH=/app/keys/jwt_public_key.pem \
    HOST=0.0.0.0 \
    PORT=8001 \
    LOG_LEVEL=info \
    OPENAI_MODEL=gpt-4o-mini \
    CORS_ORIGINS=http://localhost:3000

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')"

ENTRYPOINT ["python", "-m", "navigator"]

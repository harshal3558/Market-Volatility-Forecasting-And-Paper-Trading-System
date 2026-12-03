# ══════════════════════════════════════════════════════════════════════════════
# Dockerfile — Production container for Volatility Prediction Platform
#
# Builds a hardened, non-root, multi-stage image.
# Runs via Gunicorn (WSGI production server) — NOT Flask dev server.
#
# Build:  docker build -t volatility-prediction:latest .
# Run:    docker run -d -p 5001:5001 --env-file .env volatility-prediction:latest
# ══════════════════════════════════════════════════════════════════════════════

# ── Stage 1: Build dependencies ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Install build tools needed for compiled packages (catboost, arch, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install all packages into a prefix directory
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Security: do not run as root
RUN groupadd --gid 1001 appgroup && \
    useradd --uid 1001 --gid appgroup --no-create-home appuser

WORKDIR /app

# Copy installed packages from builder stage
COPY --from=builder /install /usr/local

# Copy project source
COPY --chown=appuser:appgroup . /app

# Create writable directories for logs and audit files
RUN mkdir -p /app/logs /app/audit_logs && \
    chown -R appuser:appgroup /app/logs /app/audit_logs

# Switch to non-root user
USER appuser

# Expose both application ports
EXPOSE 5000 5001

# ── Health check ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5001/health')"

# ── Production entry point (Gunicorn WSGI) ────────────────────────────────────
# To override: docker run ... -e GUNICORN_BIND=0.0.0.0:5000 ...
CMD ["gunicorn", \
     "--config", "gunicorn.conf.py", \
     "--bind", "0.0.0.0:5001", \
     "live_prediction.live_app:application"]

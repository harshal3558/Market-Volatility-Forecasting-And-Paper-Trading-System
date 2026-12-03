"""
gunicorn.conf.py
----------------
Production Gunicorn configuration for the Volatility Prediction platform.

Run with:
    # Live Predictor (Port 5001)
    gunicorn --config gunicorn.conf.py "live_prediction.live_app:application"

    # Static Studio (Port 5000)
    gunicorn --config gunicorn.conf.py --bind 0.0.0.0:5000 "application:application"

Environment variables can override all settings (see .env.example).
"""

import os
import multiprocessing

# ── Binding ───────────────────────────────────────────────────────────────────
bind = os.getenv("GUNICORN_BIND", "0.0.0.0:5001")

# ── Workers ───────────────────────────────────────────────────────────────────
# Formula: (2 × CPU cores) + 1 — standard recommendation for I/O-bound apps
workers = int(os.getenv("GUNICORN_WORKERS", multiprocessing.cpu_count() * 2 + 1))
threads = int(os.getenv("GUNICORN_THREADS", 2))

# Worker class: sync (default) is fine; use 'gthread' for threaded I/O
worker_class = "gthread"

# ── Timeouts ──────────────────────────────────────────────────────────────────
# Live market fetch can take ~500ms–2s; set timeout comfortably above worst case
timeout = int(os.getenv("GUNICORN_TIMEOUT", 120))
graceful_timeout = 30
keepalive = 5

# ── Logging ───────────────────────────────────────────────────────────────────
loglevel = os.getenv("GUNICORN_LOG_LEVEL", "info")
accesslog = "-"        # stdout
errorlog  = "-"        # stderr
access_log_format = '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s %(D)sµs'

# ── Security ──────────────────────────────────────────────────────────────────
# Limit request line and header sizes to prevent abuse
limit_request_line   = 4094    # bytes
limit_request_fields = 100
limit_request_field_size = 8190

# ── Process naming ────────────────────────────────────────────────────────────
proc_name = "volatility-predictor"

# ── Server hooks ─────────────────────────────────────────────────────────────
def on_starting(server):
    server.log.info("=== Volatility Prediction Server starting (Gunicorn) ===")

def on_exit(server):
    server.log.info("=== Volatility Prediction Server shutting down gracefully ===")

"""
live_app.py
-----------
Standalone Flask application for Live Stock Volatility Prediction.

Runs on port 5001 (separate from the main application.py on port 5000).

PDF Requirements addressed:
    - Logging for every route action (Python logging library)
    - Model response latency displayed and logged per request
    - Safe, testable, maintainable, portable Flask structure
    - API endpoint exposed for model testing

Routes
------
GET  /              → Landing / stock symbol search page
POST /live-predict  → Fetch live data → predict → render result
GET  /live-predict  → Redirect back to home
POST /api/predict   → JSON API endpoint  [API-KEY PROTECTED]
GET  /api/history   → Recent audit log   [API-KEY PROTECTED]
POST /api/log-action → Frontend event log [API-KEY PROTECTED]
"""

import os
import sys
import time
import logging

from flask import Flask, request, render_template, redirect, url_for, jsonify

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Load .env file if present (development convenience) ──────────────────────
from dotenv import load_dotenv
load_dotenv()

# ── Logging (reuse project logger if available, else standalone fallback) ─────
try:
    from src.volatility_prediction.logger import logging  # noqa: F811
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    )

from live_prediction.live_fetcher import LiveFetcher
from live_prediction.live_predictor import LivePredictor
from live_prediction.cache import live_cache
from src.volatility_prediction.telemetry import telemetry_tracker
from src.volatility_prediction.trading.strategy import (
    generate_trading_signal,
    backtest_volatility_strategy,
    stress_test_strategy,
)
from src.volatility_prediction.trading.risk_manager import RiskManager
from src.volatility_prediction.trading.broker import get_broker_client
from src.volatility_prediction.trading.executor import execute_volatility_trade
from src.volatility_prediction.auth import (
    require_api_key,
    register_user_key,
    validate_api_key,
    extract_api_key_from_request,
    get_current_api_key_info,
    is_auth_enforced,
)

# ── Flask app ─────────────────────────────────────────────────────────────────
application = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
)

# Secret key from environment — REQUIRED for session signing
application.config["SECRET_KEY"] = os.getenv("SECRET_KEY", os.urandom(32))

app = application

# ── Rate Limiting ─────────────────────────────────────────────────────────────
risk_manager = RiskManager()
broker_client = get_broker_client()
try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address

    limiter = Limiter(
        key_func=get_remote_address,
        app=app,
        default_limits=[os.getenv("RATE_LIMIT_DEFAULT", "120 per minute")],
        storage_uri=os.getenv("REDIS_URL", "memory://"),
    )
    logging.info("[live_app] Rate limiter initialised.")
except ImportError:
    limiter = None
    logging.warning("[live_app] Flask-Limiter not installed — rate limiting disabled.")


def _rate_limit(limit_str):
    """Applies a rate limit if limiter is available, else no-op decorator."""
    def decorator(f):
        if limiter:
            return limiter.limit(limit_str)(f)
        return f
    return decorator


logging.info("[live_app] Flask application initialised with Telemetry & Caching.")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Landing page with stock symbol search input."""
    logging.info("[live_app] GET / — serving landing page.")
    telemetry_tracker.track(
        action_type="VIEW_LANDING",
        status="SUCCESS",
        client_info={"ip": request.remote_addr, "user_agent": request.user_agent.string}
    )
    return render_template("live_home.html")


@app.route("/live-predict", methods=["GET", "POST"])
def live_predict():
    """Fetch live data for the given ticker and return a prediction with caching & telemetry."""
    if request.method == "GET":
        logging.info("[live_app] GET /live-predict — redirecting to index.")
        return redirect(url_for("index"))

    ticker = request.form.get("ticker", "").strip().upper()

    # ── Input validation & sanitization ──────────────────────────────────────
    if not ticker:
        logging.warning("[live_app] Empty ticker submitted.")
        return render_template(
            "live_home.html",
            error="Please enter a valid stock ticker symbol."
        )

    # Sanitize: allow only alphanumeric, dots, and hyphens (e.g. RELIANCE.NS, BRK-B)
    import re
    if not re.match(r'^[A-Z0-9.\-]{1,20}$', ticker):
        logging.warning("[live_app] Invalid ticker format submitted: '%s'", ticker)
        return render_template(
            "live_home.html",
            error="Invalid ticker format. Use only letters, digits, dots, or hyphens (max 20 chars).",
            searched_ticker=ticker
        )

    # ── User API Key Authentication & Verification ───────────────────────────
    client_key = extract_api_key_from_request()
    key_info = get_current_api_key_info()
    auth_required = is_auth_enforced()
    if auth_required:
        is_valid, validated_meta = validate_api_key(client_key)
        if not is_valid:
            logging.warning("[live_app] POST /live-predict rejected — unauthorized or missing API key.")
            return render_template(
                "live_home.html",
                error="Access Denied: Please provide a valid API Key using the '🔑 API Key' button in the top navigation bar.",
                searched_ticker=ticker
            )
        if validated_meta:
            key_info = {
                "key_provided": True,
                "key_prefix": validated_meta.get("key_prefix", "key"),
                "client_name": validated_meta.get("client_name", "user")
            }

    logging.info("[live_app] POST /live-predict — ticker received: '%s' (User: %s)", ticker, key_info.get("client_name"))

    # ── Wall-clock latency for the entire request (fetch + predict) ───────────
    t_req_start = time.perf_counter()

    try:
        # 1. Fetch live OHLCV + engineer features + GARCH baseline (with cache check)
        t_fetch_start = time.perf_counter()
        live_data = live_cache.get_market_data(ticker)
        if not live_data:
            logging.info("[live_app] Cache miss for '%s'. Running LiveFetcher.", ticker)
            fetcher = LiveFetcher(ticker)
            live_data = fetcher.fetch()
            # Store in cache
            live_cache.set_market_data(ticker, live_data, ttl_sec=5)
        else:
            logging.info("[live_app] Cache HIT for '%s'.", ticker)

        t_fetch_ms = round((time.perf_counter() - t_fetch_start) * 1000, 2)
        meta = live_data["meta"]
        features_df = live_data["features"]
        garch_vol = live_data.get("garch_vol")

        # 2. Run ML prediction (includes model-only latency)
        t_pred_start = time.perf_counter()
        predictor = LivePredictor()
        prediction = predictor.predict(features_df)
        t_pred_ms = round((time.perf_counter() - t_pred_start) * 1000, 2)

        # 3. Total request latency
        total_latency_ms = round((time.perf_counter() - t_req_start) * 1000, 2)

        # 4. Build OHLCV feature summary for UI display
        feature_row = features_df.iloc[0].to_dict()
        feature_summary = {
            "Open":       round(float(feature_row["Open"]), 2),
            "High":       round(float(feature_row["High"]), 2),
            "Low":        round(float(feature_row["Low"]), 2),
            "Close":      round(float(feature_row["Close"]), 2),
            "Volume":     int(feature_row["Volume"]),
            "Returns":    round(float(feature_row["Returns"]) * 100, 4),    # as %
            "Volatility": round(float(feature_row["Volatility"]) * 100, 4), # as %
        }

        # Alternative search trend data (Google Trends proxy)
        search_trends = {
            "Stock_Market":   round(float(feature_row.get("Stock_Market", 50.0)), 1),
            "Inflation":      round(float(feature_row.get("Inflation", 45.0)), 1),
            "Recession":      round(float(feature_row.get("Recession", 30.0)), 1),
            "Interest_Rates": round(float(feature_row.get("Interest_Rates", 40.0)), 1),
        }

        # 5. Format GARCH vol and delta for display
        garch_pct = round(garch_vol * 100, 2) if garch_vol is not None else None
        delta_garch = round(prediction["annualized_pct"] - garch_pct, 2) if garch_pct is not None else None

        # 6. Extract historical series for visual charting
        history = live_data.get("history", [])
        chart_labels = [h["date"] for h in history]
        chart_prices = [h["close"] for h in history]
        chart_vols = [h["volatility"] for h in history]

        # 7. Asynchronous Telemetry Tracking (Non-blocking Mongo persistence)
        telemetry_tracker.track(
            action_type="LIVE_PREDICT",
            ticker=ticker,
            status="SUCCESS",
            latency_ms=total_latency_ms,
            latency_breakdown={"fetch_ms": t_fetch_ms, "inference_ms": t_pred_ms},
            market_data=feature_summary,
            macro_sentiment=search_trends,
            prediction={
                "forecasted_vol": prediction["predicted_volatility"],
                "annualized_pct": prediction["annualized_pct"],
                "risk_tier": prediction["risk_tier"],
                "garch_pct": garch_pct,
                "delta_garch": delta_garch
            },
            client_info={
                "ip": request.remote_addr,
                "user_agent": request.user_agent.string,
                "api_key_prefix": key_info.get("key_prefix")
            }
        )

        return render_template(
            "live_home.html",
            meta=meta,
            prediction=prediction,
            feature_summary=feature_summary,
            search_trends=search_trends,
            searched_ticker=ticker,
            garch_pct=garch_pct,
            delta_garch=delta_garch,
            total_latency_ms=total_latency_ms,
            chart_labels=chart_labels,
            chart_prices=chart_prices,
            chart_vols=chart_vols,
            active_api_key=client_key,
            key_info=key_info,
        )

    except ValueError as ve:
        logging.error("[live_app] ValueError for ticker '%s': %s", ticker, ve)
        telemetry_tracker.track(
            action_type="LIVE_PREDICT",
            ticker=ticker,
            status="ERROR",
            extra_metadata={"error": str(ve)},
            client_info={"ip": request.remote_addr}
        )
        return render_template(
            "live_home.html",
            error=str(ve),
            searched_ticker=ticker,
            active_api_key=client_key,
            key_info=key_info,
        )

    except Exception as exc:
        logging.exception(
            "[live_app] Unexpected error during prediction for ticker '%s'.", ticker
        )
        telemetry_tracker.track(
            action_type="LIVE_PREDICT",
            ticker=ticker,
            status="ERROR",
            extra_metadata={"error": str(exc)},
            client_info={"ip": request.remote_addr}
        )
        return render_template(
            "live_home.html",
            error=f"An unexpected error occurred: {str(exc)}",
            searched_ticker=ticker,
        )


# ── JSON API endpoints (API-KEY PROTECTED) ────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
@require_api_key
def api_predict():
    """
    JSON REST API endpoint for live volatility prediction.

    Request body  (JSON): { "ticker": "AAPL" }
    Response      (JSON): { meta, prediction, features, garch_pct, total_latency_ms }

    Auth: Requires X-API-Key header matching API_KEY environment variable.
    """
    body = request.get_json(silent=True) or {}
    ticker = body.get("ticker", "").strip().upper()

    logging.info("[live_app] POST /api/predict — ticker: '%s'", ticker)

    if not ticker:
        logging.warning("[live_app] /api/predict called with empty ticker.")
        return jsonify({"error": "ticker is required"}), 400

    # Input validation
    import re
    if not re.match(r'^[A-Z0-9.\-]{1,20}$', ticker):
        return jsonify({"error": "Invalid ticker format."}), 400

    t_start = time.perf_counter()

    try:
        live_data = live_cache.get_market_data(ticker)
        if not live_data:
            live_data = LiveFetcher(ticker).fetch()
            live_cache.set_market_data(ticker, live_data, ttl_sec=5)

        prediction = LivePredictor().predict(live_data["features"])
        garch_vol = live_data.get("garch_vol")
        total_latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

        garch_pct_val = round(garch_vol * 100, 2) if garch_vol else None
        feat_dict = live_data["features"].iloc[0].to_dict()
        trading_signal = generate_trading_signal(
            predicted_vol=prediction["predicted_volatility"],
            current_vol=float(feat_dict.get("Volatility", prediction["predicted_volatility"])),
            daily_return=float(feat_dict.get("Returns", 0.0)),
        )

        current_auth = get_current_api_key_info()

        # Track telemetry
        telemetry_tracker.track(
            action_type="API_PREDICT",
            ticker=ticker,
            status="SUCCESS",
            latency_ms=total_latency_ms,
            market_data={k: round(float(v), 4) if isinstance(v, (int, float)) else str(v) for k, v in feat_dict.items()},
            prediction={
                "annualized_pct": prediction["annualized_pct"],
                "risk_tier": prediction["risk_tier"]
            },
            client_info={
                "ip": request.remote_addr,
                "user_agent": request.user_agent.string,
                "api_key_prefix": current_auth.get("key_prefix")
            }
        )

        return jsonify({
            "meta": live_data["meta"],
            "prediction": prediction,
            "trading_signal": trading_signal,
            "garch_pct": garch_pct_val,
            "delta_garch": round(prediction["annualized_pct"] - garch_pct_val, 2) if garch_pct_val is not None else None,
            "search_trends": {
                "Stock_Market": round(float(feat_dict.get("Stock_Market", 50.0)), 1),
                "Inflation": round(float(feat_dict.get("Inflation", 45.0)), 1),
                "Recession": round(float(feat_dict.get("Recession", 30.0)), 1),
                "Interest_Rates": round(float(feat_dict.get("Interest_Rates", 40.0)), 1),
            },
            "features": feat_dict,
            "history": live_data.get("history", []),
            "total_latency_ms": total_latency_ms,
            "auth": current_auth,
        })

    except ValueError as ve:
        logging.error("[live_app] /api/predict ValueError for '%s': %s", ticker, ve)
        return jsonify({"error": str(ve)}), 404

    except Exception as exc:
        logging.exception(
            "[live_app] /api/predict unexpected error for ticker '%s'.", ticker
        )
        return jsonify({"error": str(exc)}), 500


@app.route("/api/history", methods=["GET"])
@require_api_key
def api_history():
    """
    Returns recent application actions and prediction telemetry from MongoDB / audit store.
    Auth: Requires X-API-Key header.
    """
    limit = min(100, int(request.args.get("limit", 30)))
    records = telemetry_tracker.get_recent_history(limit=limit)
    return jsonify({
        "status": "success",
        "count": len(records),
        "history": records
    })


@app.route("/api/backtest", methods=["GET"])
@require_api_key
def api_backtest():
    """
    Runs a walk-forward next-bar backtest of the volatility-targeted strategy
    on artifacts/test.csv using the trained model.
    """
    try:
        import pandas as pd
        from src.volatility_prediction.pipelines.prediction_pipeline import PredictPipeline

        test_path = os.path.join(PROJECT_ROOT, "artifacts", "test.csv")
        if not os.path.exists(test_path):
            return jsonify({"error": "Backtest dataset artifacts/test.csv not found."}), 404

        target_vol = float(request.args.get("target_vol", 0.15))
        max_leverage = float(request.args.get("max_leverage", 1.5))
        cost_bps = float(request.args.get("cost_bps", 5.0))
        stress = request.args.get("stress", "false").lower() == "true"

        if stress:
            raw_path = os.path.join(PROJECT_ROOT, "artifacts", "raw.csv")
            data_path = raw_path if os.path.exists(raw_path) else test_path
            bt_df = pd.read_csv(data_path)
            feature_df = bt_df.drop(columns=[c for c in ["Target_Volatility", "Date"] if c in bt_df.columns])
            preds = PredictPipeline().predict(feature_df)
            results = stress_test_strategy(
                df=bt_df,
                predicted_vols=preds,
                target_vol=target_vol,
                max_leverage=max_leverage,
                transaction_cost_bps=cost_bps,
            )
            return jsonify({"status": "success", "stress_test": results})

        test_df = pd.read_csv(test_path)
        feature_df = test_df.drop(columns=[c for c in ["Target_Volatility", "Date"] if c in test_df.columns])
        preds = PredictPipeline().predict(feature_df)

        results = backtest_volatility_strategy(
            df=test_df,
            predicted_vols=preds,
            target_vol=target_vol,
            max_leverage=max_leverage,
            transaction_cost_bps=cost_bps,
        )
        return jsonify({"status": "success", "backtest": results})
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as exc:
        logging.exception("[live_app] /api/backtest failed.")
        return jsonify({"error": str(exc)}), 500


@app.route("/api/trade/status", methods=["GET"])
@require_api_key
def api_trade_status():
    """Return broker account state and active RiskManager limits/kill-switch."""
    try:
        return jsonify({
            "status": "success",
            "account": broker_client.get_account(),
            "clock": broker_client.get_market_clock(),
            "risk": risk_manager.status(),
            "live_trading_enabled": os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true",
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/trade/readiness", methods=["GET"])
@require_api_key
def api_trade_readiness():
    """Preflight checklist for paper vs. real-money trading readiness."""
    try:
        account = broker_client.get_account()
        clock = broker_client.get_market_clock()
        auth_ok = is_auth_enforced()
        model_ok = os.path.exists(os.path.join(PROJECT_ROOT, "artifacts", "model.pkl"))
        ks_clear = not risk_manager.kill_switch
        live_flag = os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true"
        broker_mode = account.get("mode", "paper")

        checks = {
            "api_auth_enforced": auth_ok,
            "model_artifact_present": model_ok,
            "kill_switch_clear": ks_clear,
            "broker_mode": broker_mode,
            "market_open": bool(clock.get("is_open", False)),
            "redis_cache_active": bool(getattr(live_cache, "use_redis", False)),
            "live_trading_enabled": live_flag,
        }
        ready_paper = model_ok and ks_clear and broker_mode in ("paper", "alpaca_paper")
        ready_live = auth_ok and model_ok and ks_clear and live_flag and broker_mode == "alpaca_live"
        return jsonify({
            "status": "success",
            "ready_for_paper_trading": ready_paper,
            "ready_for_real_money": ready_live,
            "checks": checks,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/trade/kill-switch", methods=["POST"])
@require_api_key
def api_trade_kill_switch():
    """Activate or deactivate the emergency trading kill switch."""
    body = request.get_json(silent=True) or {}
    active = bool(body.get("active", True))
    risk_manager.set_kill_switch(active)
    cancel_res = broker_client.cancel_all_orders() if active else None
    telemetry_tracker.track(
        action_type="KILL_SWITCH",
        ticker="SYSTEM",
        status="ACTIVE" if active else "CLEARED",
        client_info={"ip": request.remote_addr},
    )
    return jsonify({
        "status": "success",
        "kill_switch": risk_manager.kill_switch,
        "cancel_orders": cancel_res,
    })


@app.route("/api/trade/execute", methods=["POST"])
@require_api_key
def api_trade_execute():
    """
    Fetch live data, forecast volatility, run RiskManager checks,
    and execute a paper/live rebalancing order.
    """
    body = request.get_json(silent=True) or {}
    ticker = str(body.get("ticker", "")).strip().upper()
    if not ticker:
        return jsonify({"error": "ticker is required"}), 400

    import re
    if not re.match(r'^[A-Z0-9.\-]{1,20}$', ticker):
        return jsonify({"error": "Invalid ticker format."}), 400

    try:
        target_vol = float(body.get("target_vol", 0.15))
        live_data = live_cache.get_market_data(ticker) or LiveFetcher(ticker).fetch()
        prediction = LivePredictor().predict(live_data["features"])
        feat_dict = live_data["features"].iloc[0].to_dict()

        exec_result = execute_volatility_trade(
            ticker=ticker,
            predicted_vol=prediction["predicted_volatility"],
            current_vol=float(feat_dict.get("Volatility", prediction["predicted_volatility"])),
            current_price=float(feat_dict["Close"]),
            daily_return=float(feat_dict.get("Returns", 0.0)),
            target_vol=target_vol,
            broker=broker_client,
            risk_manager=risk_manager,
        )

        telemetry_tracker.track(
            action_type="TRADE_EXECUTE",
            ticker=ticker,
            status="FILLED" if exec_result["executed"] else "BLOCKED",
            prediction=prediction,
            extra_metadata={"reason": exec_result["reason"], "order": exec_result.get("order")},
            client_info={"ip": request.remote_addr},
        )
        return jsonify({"status": "success", **exec_result})
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as exc:
        logging.exception("[live_app] /api/trade/execute failed for '%s'.", ticker)
        return jsonify({"error": str(exc)}), 500


@app.route("/api/log-action", methods=["POST"])
@require_api_key
def api_log_action():
    """
    Receives frontend client actions (e.g. chart zoom, pan, export) to log in MongoDB.
    Auth: Requires X-API-Key header.
    """
    data = request.get_json(silent=True) or {}
    action_type = data.get("action_type", "FRONTEND_INTERACTION")
    ticker = data.get("ticker")
    metadata = data.get("metadata", {})

    # Sanitize action_type to prevent injection of arbitrary strings
    import re
    action_type = re.sub(r'[^A-Z0-9_]', '_', action_type.upper())[:64]

    telemetry_tracker.track(
        action_type=action_type,
        ticker=ticker,
        status="SUCCESS",
        extra_metadata=metadata,
        client_info={"ip": request.remote_addr, "user_agent": request.user_agent.string}
    )
    return jsonify({"status": "logged"}), 200


# ── API Key Management Endpoints ──────────────────────────────────────────────

@app.route("/api/keys/register", methods=["POST"])
def api_keys_register():
    """
    Allow users to register their own custom API key or auto-generate one.
    Accepts JSON body:
        { "client_name": "Harshal", "api_key": "my-custom-key" }  (custom_key optional)
    """
    body = request.get_json(silent=True) or {}
    client_name = body.get("client_name", "custom_user")
    custom_key = body.get("api_key")

    try:
        record = register_user_key(client_name=client_name, custom_key=custom_key)
        return jsonify({
            "status": "success",
            "message": "API key successfully registered and active.",
            "api_key": record["key"],
            "client_name": record["client_name"],
            "key_prefix": record["key_prefix"],
            "created_at": record["created_at"],
        }), 201
    except Exception as e:
        return jsonify({"error": f"Failed to register API key: {str(e)}"}), 500


@app.route("/api/keys/verify", methods=["POST"])
def api_keys_verify():
    """Verify whether a client-provided API key is valid on the server."""
    body = request.get_json(silent=True) or {}
    key = body.get("api_key", "").strip() or extract_api_key_from_request()

    is_valid, meta = validate_api_key(key)
    enforced = is_auth_enforced()

    if is_valid and meta:
        return jsonify({
            "valid": True,
            "auth_enforced": enforced,
            "client_name": meta.get("client_name", "custom_user"),
            "key_prefix": meta.get("key_prefix", "key"),
            "message": "API key is valid and active."
        }), 200

    if not enforced:
        return jsonify({
            "valid": True,
            "auth_enforced": False,
            "client_name": "open_mode_user",
            "message": "Open access mode: API key accepted and attributed."
        }), 200

    return jsonify({
        "valid": False,
        "auth_enforced": True,
        "message": "Invalid API key. Please check or register your key."
    }), 403


@app.route("/api/keys/status", methods=["GET"])
def api_keys_status():
    """Get current auth enforcement status and active key metadata."""
    current_key_info = get_current_api_key_info()
    return jsonify({
        "auth_enforced": is_auth_enforced(),
        "current_request_auth": current_key_info,
    }), 200



# ── Health check (unauthenticated — for load balancer / uptime monitors) ──────

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for load balancers and uptime monitors."""
    return jsonify({"status": "ok", "service": "volatility-live-predictor"}), 200


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Read configuration from environment variables
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.getenv("PORT_LIVE", 5001))

    print("=" * 60)
    print("  Live Stock Volatility Predictor")
    print(f"  Running at: http://localhost:{port}")
    print(f"  Debug mode: {debug_mode}")
    print(f"  Auth enabled: {os.getenv('API_KEY', '') != ''}")
    print("  Telemetry & Audit: http://localhost:{port}/api/history")
    print("=" * 60)
    print("  ⚠️  For production, run via Gunicorn:")
    print("  gunicorn --config gunicorn.conf.py 'live_prediction.live_app:application'")
    print("=" * 60)

    logging.info("[live_app] Starting Flask server on port %d. Debug=%s", port, debug_mode)
    app.run(host="0.0.0.0", port=port, debug=debug_mode)

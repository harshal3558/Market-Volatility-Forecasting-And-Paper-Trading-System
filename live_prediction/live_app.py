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
POST /api/predict   → JSON API endpoint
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

# ── Flask app ─────────────────────────────────────────────────────────────────
application = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
)
app = application

logging.info("[live_app] Flask application initialised.")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Landing page with stock symbol search input."""
    logging.info("[live_app] GET / — serving landing page.")
    return render_template("live_home.html")


@app.route("/live-predict", methods=["GET", "POST"])
def live_predict():
    """Fetch live data for the given ticker and return a prediction."""
    if request.method == "GET":
        logging.info("[live_app] GET /live-predict — redirecting to index.")
        return redirect(url_for("index"))

    ticker = request.form.get("ticker", "").strip().upper()
    logging.info("[live_app] POST /live-predict — ticker received: '%s'", ticker)

    if not ticker:
        logging.warning("[live_app] Empty ticker submitted.")
        return render_template(
            "live_home.html",
            error="Please enter a valid stock ticker symbol."
        )

    # ── Wall-clock latency for the entire request (fetch + predict) ───────────
    t_req_start = time.perf_counter()

    try:
        # 1. Fetch live OHLCV + engineer features + GARCH baseline
        logging.info("[live_app] Starting LiveFetcher for '%s'.", ticker)
        fetcher = LiveFetcher(ticker)
        live_data = fetcher.fetch()

        meta = live_data["meta"]
        features_df = live_data["features"]
        garch_vol = live_data.get("garch_vol")

        logging.info(
            "[live_app] LiveFetcher complete for '%s' — last close: %s",
            ticker, meta.get("last_price")
        )

        # 2. Run ML prediction (includes model-only latency)
        logging.info("[live_app] Running LivePredictor for '%s'.", ticker)
        predictor = LivePredictor()
        prediction = predictor.predict(features_df)

        # 3. Total request latency
        total_latency_ms = round((time.perf_counter() - t_req_start) * 1000, 2)
        logging.info(
            "[live_app] Prediction for '%s' — vol=%.4f, tier=%s, "
            "model_latency=%.2f ms, total_latency=%.2f ms",
            ticker,
            prediction["predicted_volatility"],
            prediction["risk_tier"],
            prediction["latency_ms"],
            total_latency_ms,
        )

        # 4. Build OHLCV feature summary for UI display
        feature_row = features_df.iloc[0].to_dict()
        feature_summary = {
            "Open":       round(feature_row["Open"], 2),
            "High":       round(feature_row["High"], 2),
            "Low":        round(feature_row["Low"], 2),
            "Close":      round(feature_row["Close"], 2),
            "Volume":     int(feature_row["Volume"]),
            "Returns":    round(feature_row["Returns"] * 100, 4),    # as %
            "Volatility": round(feature_row["Volatility"] * 100, 4), # as %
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
        )

    except ValueError as ve:
        logging.error("[live_app] ValueError for ticker '%s': %s", ticker, ve)
        return render_template(
            "live_home.html",
            error=str(ve),
            searched_ticker=ticker
        )

    except Exception as exc:
        logging.exception(
            "[live_app] Unexpected error during prediction for ticker '%s'.", ticker
        )
        return render_template(
            "live_home.html",
            error=f"An unexpected error occurred: {str(exc)}",
            searched_ticker=ticker,
        )


# ── JSON API endpoint ─────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    JSON REST API endpoint for live volatility prediction.

    Request body  (JSON): { "ticker": "AAPL" }
    Response      (JSON): { meta, prediction, features, garch_pct }

    PDF requirement: expose solution as an API for model testing.
    """
    body = request.get_json(silent=True) or {}
    ticker = body.get("ticker", "").strip().upper()

    logging.info("[live_app] POST /api/predict — ticker: '%s'", ticker)

    if not ticker:
        logging.warning("[live_app] /api/predict called with empty ticker.")
        return jsonify({"error": "ticker is required"}), 400

    t_start = time.perf_counter()

    try:
        live_data = LiveFetcher(ticker).fetch()
        prediction = LivePredictor().predict(live_data["features"])
        garch_vol = live_data.get("garch_vol")
        total_latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

        logging.info(
            "[live_app] /api/predict success for '%s' — latency=%.2f ms",
            ticker, total_latency_ms
        )

        garch_pct_val = round(garch_vol * 100, 2) if garch_vol else None
        feat_dict = live_data["features"].iloc[0].to_dict()

        return jsonify({
            "meta": live_data["meta"],
            "prediction": prediction,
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
        })

    except ValueError as ve:
        logging.error("[live_app] /api/predict ValueError for '%s': %s", ticker, ve)
        return jsonify({"error": str(ve)}), 404

    except Exception as exc:
        logging.exception(
            "[live_app] /api/predict unexpected error for ticker '%s'.", ticker
        )
        return jsonify({"error": str(exc)}), 500


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Live Stock Volatility Predictor")
    print("  Running at: http://localhost:5001")
    print("=" * 60)
    logging.info("[live_app] Starting Flask server on port 5001.")
    app.run(host="0.0.0.0", port=5001, debug=True)

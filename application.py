"""
application.py
--------------
Static Scenario Studio — Flask web app for manual what-if volatility prediction.
Runs on port 5000 (separate from the live predictor on port 5001).
"""

import os
import sys
import re

from flask import Flask, request, render_template
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.volatility_prediction.pipelines.prediction_pipeline import CustomData, PredictPipeline

application = Flask(__name__)

# Secret key loaded from environment — never hardcoded
application.config["SECRET_KEY"] = os.getenv("SECRET_KEY", os.urandom(32))

app = application


def _safe_float(value, default: float) -> float:
    """Safely parse a float from form input, returning default on failure."""
    try:
        val = float(value)
        # Reject NaN and infinity
        if val != val or val in (float("inf"), float("-inf")):
            return default
        return val
    except (TypeError, ValueError):
        return default


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')

    try:
        # ── Input validation & sanitization ──────────────────────────────────
        data = CustomData(
            Open=_safe_float(request.form.get('Open'), 4500.0),
            High=_safe_float(request.form.get('High'), 4550.0),
            Low=_safe_float(request.form.get('Low'), 4480.0),
            Close=_safe_float(request.form.get('Close'), 4520.0),
            Volume=_safe_float(request.form.get('Volume'), 35_000_000),
            Returns=_safe_float(request.form.get('Returns'), 0.005),
            Volatility=_safe_float(request.form.get('Volatility'), 0.15),
            Stock_Market=_safe_float(request.form.get('Stock_Market'), 50.0),
            Inflation=_safe_float(request.form.get('Inflation'), 45.0),
            Recession=_safe_float(request.form.get('Recession'), 30.0),
            Interest_Rates=_safe_float(request.form.get('Interest_Rates'), 40.0),
        )

        pred_df = data.get_data_as_data_frame()

        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)

        predicted_vol = float(results[0])
        annualized_vol_pct = round(predicted_vol * 100, 2)

        # Volatility classification
        if predicted_vol < 0.12:
            risk_level = "Low Volatility (Stable Market)"
            badge_class = "risk-low"
        elif predicted_vol < 0.22:
            risk_level = "Moderate Volatility (Normal Market Fluctuations)"
            badge_class = "risk-moderate"
        else:
            risk_level = "High Volatility (Turbulent / Elevated Risk)"
            badge_class = "risk-high"

        prediction_text = f"Forecasted Volatility: {annualized_vol_pct}% ({risk_level})"

        return render_template(
            'home.html',
            results=prediction_text,
            predicted_val=annualized_vol_pct,
            risk_level=risk_level,
            badge_class=badge_class
        )

    except Exception as e:
        app.logger.error("Error during prediction: %s", e, exc_info=True)
        return render_template('home.html', results="Error processing prediction. Please check your inputs.")


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint for load balancers."""
    return {"status": "ok", "service": "volatility-static-studio"}, 200


if __name__ == "__main__":
    # ⚠️  For production, use Gunicorn or Waitress — NOT the Flask dev server.
    # Production: gunicorn --config gunicorn.conf.py --bind 0.0.0.0:5000 "application:application"
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.getenv("PORT_STATIC", 5000))

    print("=" * 60)
    print("  Static Scenario Studio")
    print(f"  Running at: http://localhost:{port}")
    print(f"  Debug mode: {debug_mode}")
    print("  ⚠️  For production, run via Gunicorn:")
    print(f"  gunicorn --config gunicorn.conf.py --bind 0.0.0.0:{port} 'application:application'")
    print("=" * 60)

    app.run(host="0.0.0.0", port=port, debug=debug_mode)

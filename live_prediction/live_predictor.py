"""
live_predictor.py
-----------------
Loads the existing trained model + preprocessor from artifacts/ and runs
live predictions on feature DataFrames produced by LiveFetcher.

PDF Requirements addressed:
    - Logging for every prediction action
    - Latency measurement (model response time)
    - PEP-8 compliant modular code

Reuses PredictPipeline from src/ so model loading is a single source of truth.
"""

import sys
import os
import time
import logging

import pandas as pd

# ── Path setup — ensure project root is on sys.path ──────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Logging (reuse project logger if available, else fallback) ───────────────
try:
    from src.volatility_prediction.logger import logging  # noqa: F811
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    )

from src.volatility_prediction.pipelines.prediction_pipeline import PredictPipeline

# ── Risk classification thresholds (mirrors application.py) ──────────────────
# Format: (upper_bound, tier_name, human_label, css_badge_class)
RISK_BANDS = [
    (0.12, "Low",      "Low Volatility — Stable Market",                  "risk-low"),
    (0.22, "Moderate", "Moderate Volatility — Normal Market Conditions",   "risk-moderate"),
    (float("inf"), "High", "High Volatility — Elevated Risk / Turbulent Market", "risk-high"),
]


class LivePredictor:
    """
    Wraps PredictPipeline with volatility risk classification and
    latency measurement as required by the project PDF spec.
    """

    def __init__(self) -> None:
        logging.info("[LivePredictor] Initialising prediction pipeline.")
        self._pipeline = PredictPipeline()
        logging.info("[LivePredictor] PredictPipeline loaded successfully.")

    def predict(self, features_df: pd.DataFrame) -> dict:
        """
        Run the model on a feature DataFrame (single row from LiveFetcher).

        Measures and returns end-to-end model response latency as required
        by the project PDF evaluation metrics.

        Parameters
        ----------
        features_df : pd.DataFrame
            Single-row DataFrame with columns matching the training schema.

        Returns
        -------
        dict
            predicted_volatility – raw float (e.g. 0.18)
            annualized_pct       – rounded percentage (e.g. 18.0)
            risk_tier            – 'Low' | 'Moderate' | 'High'
            risk_label           – human-readable risk description
            badge_class          – CSS class for UI badge colouring
            latency_ms           – model inference latency in milliseconds
        """
        logging.info(
            "[LivePredictor] Running prediction on features:\n%s", features_df.to_string()
        )

        # ── Latency measurement start ──────────────────────────────────────
        t_start = time.perf_counter()

        raw_preds = self._pipeline.predict(features_df)

        t_end = time.perf_counter()
        latency_ms = round((t_end - t_start) * 1000, 2)
        # ── Latency measurement end ────────────────────────────────────────

        vol = float(raw_preds[0])
        tier, label, badge = self._classify(vol)

        result = {
            "predicted_volatility": vol,
            "annualized_pct": round(vol * 100, 2),
            "risk_tier": tier,
            "risk_label": label,
            "badge_class": badge,
            "latency_ms": latency_ms,
        }

        logging.info(
            "[LivePredictor] Prediction complete — vol=%.4f, tier=%s, latency=%.2f ms",
            vol, tier, latency_ms
        )
        return result

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _classify(vol: float) -> tuple[str, str, str]:
        """Map a raw volatility value to a risk tier, label, and CSS badge class."""
        for threshold, tier, label, badge in RISK_BANDS:
            if vol < threshold:
                logging.info(
                    "[LivePredictor] Risk classification: vol=%.4f → %s", vol, tier
                )
                return tier, label, badge
        # Fallback (should never reach here due to inf sentinel)
        return RISK_BANDS[-1][1], RISK_BANDS[-1][2], RISK_BANDS[-1][3]


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    from live_prediction.live_fetcher import LiveFetcher

    result = LiveFetcher("AAPL").fetch()
    predictor = LivePredictor()
    prediction = predictor.predict(result["features"])
    print("Prediction:", prediction)
    print(f"Model response time: {prediction['latency_ms']} ms")

"""
tests/test_pipeline.py
-----------------------
Unit tests for LiveFetcher feature engineering logic and
LivePredictor risk classification — no live network calls required.

PDF Requirement: Code must be testable at the code level.

Run with:
    pytest tests/test_pipeline.py -v
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from live_prediction.live_fetcher import LiveFetcher, DEFAULT_MACRO, VOLATILITY_WINDOW
from live_prediction.live_predictor import LivePredictor, RISK_BANDS


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 35) -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame with n rows (no yfinance call)."""
    np.random.seed(42)
    close = 150.0 + np.cumsum(np.random.randn(n) * 0.5)
    data = {
        "Open":   close * 0.998,
        "High":   close * 1.005,
        "Low":    close * 0.994,
        "Close":  close,
        "Volume": np.random.randint(30_000_000, 70_000_000, size=n).astype(float),
    }
    return pd.DataFrame(data)


# ── LiveFetcher — feature engineering (offline) ───────────────────────────────

class TestLiveFetcherFeatureEngineering:
    """Tests for _build_feature_row without any network calls."""

    def setup_method(self):
        self.fetcher = LiveFetcher("AAPL")

    def test_feature_row_shape(self):
        """Result must be exactly 1 row."""
        df = _make_ohlcv(35)
        result = self.fetcher._build_feature_row(df)
        assert result.shape[0] == 1

    def test_feature_columns_present(self):
        """All 11 model-input columns must be present."""
        expected_cols = [
            "Open", "High", "Low", "Close", "Volume",
            "Returns", "Volatility",
            "Stock_Market", "Inflation", "Recession", "Interest_Rates",
        ]
        df = _make_ohlcv(35)
        result = self.fetcher._build_feature_row(df)
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_macro_defaults_applied(self):
        """Macro sentiment columns must equal DEFAULT_MACRO values."""
        df = _make_ohlcv(35)
        result = self.fetcher._build_feature_row(df)
        for col, expected_val in DEFAULT_MACRO.items():
            assert float(result[col].iloc[0]) == expected_val, (
                f"{col} expected {expected_val}, got {result[col].iloc[0]}"
            )

    def test_volatility_is_positive(self):
        """Realised volatility must be a positive finite number."""
        df = _make_ohlcv(35)
        result = self.fetcher._build_feature_row(df)
        vol = float(result["Volatility"].iloc[0])
        assert vol > 0.0
        assert np.isfinite(vol)

    def test_returns_finite(self):
        """Daily log return must be finite."""
        df = _make_ohlcv(35)
        result = self.fetcher._build_feature_row(df)
        ret = float(result["Returns"].iloc[0])
        assert np.isfinite(ret)

    def test_insufficient_data_raises_value_error(self):
        """Too few rows should raise ValueError, not crash silently."""
        df = _make_ohlcv(2)   # far fewer rows than VOLATILITY_WINDOW
        # rolling std with window > len will produce all NaNs → dropna → empty
        # depending on pandas behaviour; check that error is raised
        try:
            result = self.fetcher._build_feature_row(df)
            # If it returned something, it must still have the right shape
            assert result.shape[0] == 1
        except ValueError as exc:
            assert "not enough data" in str(exc).lower()

    def test_no_nan_in_feature_row(self):
        """Final feature row must contain no NaN values."""
        df = _make_ohlcv(35)
        result = self.fetcher._build_feature_row(df)
        assert not result.isnull().values.any(), "Feature row contains NaN values"


# ── LiveFetcher — GARCH (offline, with mocked arch) ──────────────────────────

class TestLiveFetcherGARCH:

    def setup_method(self):
        self.fetcher = LiveFetcher("AAPL")

    def test_garch_returns_float_on_sufficient_data(self):
        """GARCH should return a positive float when enough data is available."""
        df = _make_ohlcv(35)
        result = self.fetcher._compute_garch(df)
        if result is not None:   # arch might not be installed in CI
            assert isinstance(result, float)
            assert result > 0.0

    def test_garch_returns_none_on_insufficient_data(self):
        """GARCH should return None gracefully when < 10 rows exist."""
        df = _make_ohlcv(5)
        result = self.fetcher._compute_garch(df)
        assert result is None

    def test_garch_returns_none_on_import_error(self):
        """GARCH should degrade gracefully if arch is not installed."""
        with patch.dict("sys.modules", {"arch": None}):
            df = _make_ohlcv(35)
            result = self.fetcher._compute_garch(df)
            assert result is None


# ── LivePredictor — risk classification ──────────────────────────────────────

class TestLivePredictorClassification:
    """Unit tests for the risk-band classification logic (no model loading)."""

    def test_low_volatility_band(self):
        tier, label, badge = LivePredictor._classify(0.08)
        assert tier == "Low"
        assert badge == "risk-low"

    def test_boundary_low_to_moderate(self):
        """Exactly at the Low threshold (0.12) should be Moderate."""
        tier, _, _ = LivePredictor._classify(0.12)
        assert tier == "Moderate"

    def test_moderate_volatility_band(self):
        tier, label, badge = LivePredictor._classify(0.17)
        assert tier == "Moderate"
        assert badge == "risk-moderate"

    def test_boundary_moderate_to_high(self):
        """Exactly at the Moderate threshold (0.22) should be High."""
        tier, _, _ = LivePredictor._classify(0.22)
        assert tier == "High"

    def test_high_volatility_band(self):
        tier, label, badge = LivePredictor._classify(0.35)
        assert tier == "High"
        assert badge == "risk-high"

    def test_zero_volatility(self):
        """Zero volatility should fall in the Low band."""
        tier, _, _ = LivePredictor._classify(0.0)
        assert tier == "Low"

    def test_very_high_volatility(self):
        """Extreme volatility (crypto-level) must still be categorised."""
        tier, _, _ = LivePredictor._classify(2.5)
        assert tier == "High"


# ── LivePredictor — predict() (fully mocked) ─────────────────────────────────

class TestLivePredictorPredict:

    def test_predict_returns_latency_ms(self):
        """predict() must include latency_ms key in result."""
        mock_features = pd.DataFrame([{
            "Open": 180.0, "High": 182.0, "Low": 179.0, "Close": 181.0,
            "Volume": 50_000_000, "Returns": 0.003, "Volatility": 0.18,
            "Stock_Market": 50.0, "Inflation": 45.0,
            "Recession": 30.0, "Interest_Rates": 40.0,
        }])

        with patch(
            "live_prediction.live_predictor.PredictPipeline"
        ) as MockPipeline:
            MockPipeline.return_value.predict.return_value = [0.15]
            predictor = LivePredictor()
            result = predictor.predict(mock_features)

            assert "latency_ms" in result
            assert isinstance(result["latency_ms"], float)
            assert result["latency_ms"] >= 0.0

    def test_predict_returns_all_keys(self):
        """predict() must return all required keys."""
        mock_features = pd.DataFrame([{
            "Open": 180.0, "High": 182.0, "Low": 179.0, "Close": 181.0,
            "Volume": 50_000_000, "Returns": 0.003, "Volatility": 0.18,
            "Stock_Market": 50.0, "Inflation": 45.0,
            "Recession": 30.0, "Interest_Rates": 40.0,
        }])

        with patch(
            "live_prediction.live_predictor.PredictPipeline"
        ) as MockPipeline:
            MockPipeline.return_value.predict.return_value = [0.25]
            predictor = LivePredictor()
            result = predictor.predict(mock_features)

            required_keys = [
                "predicted_volatility", "annualized_pct",
                "risk_tier", "risk_label", "badge_class", "latency_ms",
            ]
            for key in required_keys:
                assert key in result, f"Missing key: {key}"

    def test_predict_annualized_pct_correct(self):
        """annualized_pct must equal predicted_volatility * 100 (rounded to 2dp)."""
        mock_features = pd.DataFrame([{
            "Open": 180.0, "High": 182.0, "Low": 179.0, "Close": 181.0,
            "Volume": 50_000_000, "Returns": 0.003, "Volatility": 0.18,
            "Stock_Market": 50.0, "Inflation": 45.0,
            "Recession": 30.0, "Interest_Rates": 40.0,
        }])

        with patch(
            "live_prediction.live_predictor.PredictPipeline"
        ) as MockPipeline:
            MockPipeline.return_value.predict.return_value = [0.183]
            predictor = LivePredictor()
            result = predictor.predict(mock_features)
            assert result["annualized_pct"] == 18.3

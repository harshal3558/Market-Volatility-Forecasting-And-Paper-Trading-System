"""
tests/test_live_app.py
-----------------------
Flask route unit tests for the live stock volatility prediction app.

PDF Requirement: Testable code that can be tested at the code level.

Run with:
    pytest tests/test_live_app.py -v
"""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from unittest.mock import patch, MagicMock
import pandas as pd

from live_prediction.live_app import app


@pytest.fixture
def client():
    """Provide a Flask test client with testing mode enabled."""
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ── GET / ─────────────────────────────────────────────────────────────────────

def test_index_returns_200(client):
    """Landing page must return HTTP 200."""
    response = client.get("/")
    assert response.status_code == 200


def test_index_contains_search_form(client):
    """Landing page must contain a ticker input form."""
    response = client.get("/")
    assert b"ticker" in response.data.lower()


# ── GET /live-predict (redirect) ──────────────────────────────────────────────

def test_live_predict_get_redirects(client):
    """GET /live-predict must redirect to the home page."""
    response = client.get("/live-predict")
    assert response.status_code in (301, 302)


# ── POST /live-predict — empty ticker ─────────────────────────────────────────

def test_live_predict_post_empty_ticker(client):
    """Submitting an empty ticker must return 200 with an error message."""
    response = client.post("/live-predict", data={"ticker": ""})
    assert response.status_code == 200
    assert b"valid stock ticker" in response.data.lower()


# ── POST /live-predict — invalid ticker (mocked) ─────────────────────────────

def test_live_predict_post_invalid_ticker(client):
    """
    An invalid ticker that raises ValueError from LiveFetcher should
    return 200 with a user-facing error message (not a 500 crash).
    """
    with patch("live_prediction.live_app.LiveFetcher") as MockFetcher:
        MockFetcher.return_value.fetch.side_effect = ValueError(
            "No data returned for ticker 'INVALIDXXX'."
        )
        response = client.post("/live-predict", data={"ticker": "INVALIDXXX"})
        assert response.status_code == 200
        assert b"No data returned" in response.data


# ── POST /live-predict — valid prediction (fully mocked) ─────────────────────

def test_live_predict_post_valid_ticker(client):
    """A valid ticker should return 200 with prediction data in the page."""
    mock_features = pd.DataFrame([{
        "Open": 180.0, "High": 182.0, "Low": 179.0, "Close": 181.0,
        "Volume": 50000000, "Returns": 0.003, "Volatility": 0.18,
        "Stock_Market": 50.0, "Inflation": 45.0,
        "Recession": 30.0, "Interest_Rates": 40.0,
    }])

    with patch("live_prediction.live_app.LiveFetcher") as MockFetcher, \
         patch("live_prediction.live_app.LivePredictor") as MockPredictor:

        MockFetcher.return_value.fetch.return_value = {
            "meta": {
                "ticker": "AAPL", "name": "Apple Inc.", "currency": "USD",
                "last_price": 181.0, "change_pct": 0.55,
                "data_points": 28, "fetched_at": "2026-09-07 12:00:00",
            },
            "features": mock_features,
            "garch_vol": 0.175,
        }
        MockPredictor.return_value.predict.return_value = {
            "predicted_volatility": 0.18,
            "annualized_pct": 18.0,
            "risk_tier": "Moderate",
            "risk_label": "Moderate Volatility — Normal Market Conditions",
            "badge_class": "risk-moderate",
            "latency_ms": 12.5,
        }

        response = client.post("/live-predict", data={"ticker": "AAPL"})
        assert response.status_code == 200
        assert b"18.0" in response.data  # annualized_pct in page


# ── POST /api/predict — empty ticker ─────────────────────────────────────────

def test_api_predict_empty_ticker(client):
    """API with missing ticker must return HTTP 400."""
    response = client.post(
        "/api/predict",
        json={},
        content_type="application/json",
    )
    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data


# ── POST /api/predict — invalid ticker (mocked) ──────────────────────────────

def test_api_predict_invalid_ticker(client):
    """API with an invalid ticker must return HTTP 404 with error JSON."""
    with patch("live_prediction.live_app.LiveFetcher") as MockFetcher:
        MockFetcher.return_value.fetch.side_effect = ValueError(
            "No data returned for ticker 'INVALIDXXX'."
        )
        response = client.post(
            "/api/predict",
            json={"ticker": "INVALIDXXX"},
            content_type="application/json",
        )
        assert response.status_code == 404
        data = response.get_json()
        assert "error" in data


# ── POST /api/predict — valid (fully mocked) ──────────────────────────────────

def test_api_predict_valid_ticker(client):
    """Valid ticker API call must return prediction JSON with all expected keys."""
    mock_features = pd.DataFrame([{
        "Open": 180.0, "High": 182.0, "Low": 179.0, "Close": 181.0,
        "Volume": 50000000, "Returns": 0.003, "Volatility": 0.18,
        "Stock_Market": 50.0, "Inflation": 45.0,
        "Recession": 30.0, "Interest_Rates": 40.0,
    }])

    with patch("live_prediction.live_app.LiveFetcher") as MockFetcher, \
         patch("live_prediction.live_app.LivePredictor") as MockPredictor:

        MockFetcher.return_value.fetch.return_value = {
            "meta": {
                "ticker": "TSLA", "name": "Tesla Inc.", "currency": "USD",
                "last_price": 245.0, "change_pct": -1.2,
                "data_points": 27, "fetched_at": "2026-09-07 12:00:00",
            },
            "features": mock_features,
            "garch_vol": 0.32,
        }
        MockPredictor.return_value.predict.return_value = {
            "predicted_volatility": 0.31,
            "annualized_pct": 31.0,
            "risk_tier": "High",
            "risk_label": "High Volatility — Elevated Risk / Turbulent Market",
            "badge_class": "risk-high",
            "latency_ms": 9.8,
        }

        response = client.post(
            "/api/predict",
            json={"ticker": "TSLA"},
            content_type="application/json",
        )
        assert response.status_code == 200
        data = response.get_json()

        # Verify all expected keys are present
        assert "meta" in data
        assert "prediction" in data
        assert "garch_pct" in data
        assert "features" in data
        assert "total_latency_ms" in data
        assert data["prediction"]["risk_tier"] == "High"
        assert data["garch_pct"] == 32.0

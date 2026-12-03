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


# ── Health Endpoint ──────────────────────────────────────────────────────────

def test_live_app_health(client):
    """Health check endpoint must return HTTP 200 with service info."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["service"] == "volatility-live-predictor"


# ── Regex Sanitization ────────────────────────────────────────────────────────

def test_api_predict_malformed_ticker_regex(client):
    """API must reject tickers containing special/dangerous characters."""
    bad_tickers = ["AAPL; DROP TABLE", "<script>alert(1)</script>", "AAPL/../", "TOOLONGTICKEREXCEEDINGTWENTYCHARS"]
    for bad in bad_tickers:
        response = client.post(
            "/api/predict",
            json={"ticker": bad},
            content_type="application/json"
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "Invalid ticker format" in data.get("error", "")


# ── API Key Authentication ────────────────────────────────────────────────────

def test_api_predict_auth_enforcement(client, monkeypatch):
    """When API_KEY is set, requests must include a matching X-API-Key header."""
    secret = "test-secret-api-key-12345"
    monkeypatch.setenv("API_KEY", secret)

    # 1. Missing header -> 403
    res_missing = client.post(
        "/api/predict",
        json={"ticker": "AAPL"},
        content_type="application/json"
    )
    assert res_missing.status_code == 403
    assert "Missing X-API-Key" in res_missing.get_json()["message"]

    # 2. Invalid key -> 403
    res_invalid = client.post(
        "/api/predict",
        json={"ticker": "AAPL"},
        headers={"X-API-Key": "wrong-key"},
        content_type="application/json"
    )
    assert res_invalid.status_code == 403
    assert "Invalid API key" in res_invalid.get_json()["message"]

    # 3. Valid key -> proceeds to handler
    with patch("live_prediction.live_app.LiveFetcher") as MockFetcher, \
         patch("live_prediction.live_app.LivePredictor") as MockPredictor:

        mock_features = pd.DataFrame([{
            "Open": 180.0, "High": 182.0, "Low": 179.0, "Close": 181.0,
            "Volume": 50000000, "Returns": 0.003, "Volatility": 0.18,
            "Stock_Market": 50.0, "Inflation": 45.0,
            "Recession": 30.0, "Interest_Rates": 40.0,
        }])
        MockFetcher.return_value.fetch.return_value = {
            "meta": {"ticker": "AAPL", "name": "Apple Inc."},
            "features": mock_features,
            "garch_vol": 0.17,
        }
        MockPredictor.return_value.predict.return_value = {
            "predicted_volatility": 0.18,
            "annualized_pct": 18.0,
            "risk_tier": "Moderate",
        }

        res_valid = client.post(
            "/api/predict",
            json={"ticker": "AAPL"},
            headers={"X-API-Key": secret},
            content_type="application/json"
        )
        assert res_valid.status_code == 200
        data = res_valid.get_json()
        assert "auth" in data


# ── Custom User API Key Registration & Inference ──────────────────────────────

def test_api_keys_register_and_verify(client):
    """User can register a custom API key or auto-generate one, and verify it."""
    # 1. Auto-generate key for user
    res_gen = client.post(
        "/api/keys/register",
        json={"client_name": "TestTrader"},
        content_type="application/json"
    )
    assert res_gen.status_code == 201
    gen_data = res_gen.get_json()
    assert gen_data["status"] == "success"
    assert gen_data["api_key"].startswith("sk-vol-")
    assert gen_data["client_name"] == "TestTrader"
    generated_key = gen_data["api_key"]

    # 2. Verify the generated key
    res_ver = client.post(
        "/api/keys/verify",
        json={"api_key": generated_key},
        content_type="application/json"
    )
    assert res_ver.status_code == 200
    ver_data = res_ver.get_json()
    assert ver_data["valid"] is True
    assert ver_data["client_name"] == "TestTrader"

    # 3. Register a user's own custom key
    my_custom_key = "my-custom-algo-key-999"
    res_cust = client.post(
        "/api/keys/register",
        json={"client_name": "HarshalAlgo", "api_key": my_custom_key},
        content_type="application/json"
    )
    assert res_cust.status_code == 201
    assert res_cust.get_json()["api_key"] == my_custom_key

    # 4. Verify custom key
    res_ver_cust = client.post(
        "/api/keys/verify",
        json={"api_key": my_custom_key},
        content_type="application/json"
    )
    assert res_ver_cust.status_code == 200
    assert res_ver_cust.get_json()["valid"] is True
    assert res_ver_cust.get_json()["client_name"] == "HarshalAlgo"


def test_api_predict_with_user_registered_key(client, monkeypatch):
    """Prediction executed with a user's registered key should succeed and attribute to them."""
    # Enforce auth via an environment master key
    monkeypatch.setenv("API_KEY", "master-system-secret")

    # Register user's custom key
    user_key = "user-specific-key-xyz"
    client.post(
        "/api/keys/register",
        json={"client_name": "QuantTraderPro", "api_key": user_key},
        content_type="application/json"
    )

    with patch("live_prediction.live_app.LiveFetcher") as MockFetcher, \
         patch("live_prediction.live_app.LivePredictor") as MockPredictor:

        mock_features = pd.DataFrame([{
            "Open": 180.0, "High": 182.0, "Low": 179.0, "Close": 181.0,
            "Volume": 50000000, "Returns": 0.003, "Volatility": 0.18,
            "Stock_Market": 50.0, "Inflation": 45.0,
            "Recession": 30.0, "Interest_Rates": 40.0,
        }])
        MockFetcher.return_value.fetch.return_value = {
            "meta": {"ticker": "AAPL", "name": "Apple Inc."},
            "features": mock_features,
            "garch_vol": 0.17,
        }
        MockPredictor.return_value.predict.return_value = {
            "predicted_volatility": 0.18,
            "annualized_pct": 18.0,
            "risk_tier": "Moderate",
        }

        # Call with user's key
        res = client.post(
            "/api/predict",
            json={"ticker": "AAPL"},
            headers={"X-API-Key": user_key},
            content_type="application/json"
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["auth"]["client_name"] == "QuantTraderPro"
        assert data["auth"]["key_provided"] is True


def test_api_keys_status(client):
    """Status endpoint should return auth enforcement state."""
    res = client.get("/api/keys/status")
    assert res.status_code == 200
    data = res.get_json()
    assert "auth_enforced" in data
    assert "current_request_auth" in data



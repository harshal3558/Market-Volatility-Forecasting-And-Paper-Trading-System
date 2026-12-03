import sys
import os

sys.path.append(os.getcwd())

from application import app


def test_index_route():
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"Market Volatility Intelligence" in response.data or b"Predict Market Volatility" in response.data


def test_predict_get():
    client = app.test_client()
    response = client.get("/predictdata")
    assert response.status_code == 200
    assert b"Volatility Prediction Dashboard" in response.data


def test_health_route():
    """Verify /health endpoint returns 200 and ok status."""
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["service"] == "volatility-static-studio"


def test_predict_post_input_sanitization():
    """Verify malformed/NaN/Inf form inputs are safely handled without server crash."""
    client = app.test_client()
    response = client.post("/predictdata", data={
        "Open": "invalid_number",
        "High": "NaN",
        "Low": "Infinity",
        "Close": "4500",
        "Volume": "-999",
        "Returns": "0.01",
        "Volatility": "0.15",
        "Stock_Market": "50",
        "Inflation": "45",
        "Recession": "30",
        "Interest_Rates": "40"
    })
    assert response.status_code == 200
    assert b"AI Model Volatility Forecast" in response.data or b"result-value" in response.data


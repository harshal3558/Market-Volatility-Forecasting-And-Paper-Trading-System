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

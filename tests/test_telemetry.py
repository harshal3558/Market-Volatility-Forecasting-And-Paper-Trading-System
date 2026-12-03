"""
Unit tests for Telemetry, MongoManager, and In-Memory Caching
"""

import time
import pytest
from src.volatility_prediction.database.mongo_manager import MongoManager
from src.volatility_prediction.telemetry import TelemetryTracker
from live_prediction.cache import InMemoryTTLCache, LiveMarketCache
from live_prediction.live_app import app


def test_in_memory_ttl_cache():
    cache = InMemoryTTLCache(default_ttl_sec=1)
    cache.set("test_key", {"foo": "bar"}, ttl_sec=1)
    assert cache.get("test_key") == {"foo": "bar"}
    
    # Wait for TTL expiry
    time.sleep(1.1)
    assert cache.get("test_key") is None


def test_live_market_cache():
    market_cache = LiveMarketCache()
    sample_data = {"meta": {"ticker": "AAPL"}, "last_price": 220.0}
    market_cache.set_market_data("AAPL", sample_data, ttl_sec=5)
    
    retrieved = market_cache.get_market_data("AAPL")
    assert retrieved is not None
    assert retrieved["last_price"] == 220.0


def test_mongo_manager_local_fallback(tmp_path):
    # Test MongoManager graceful storage
    manager = MongoManager(uri="mongodb://invalid_host:27017")
    event = {
        "action_type": "TEST_ACTION",
        "ticker": "AAPL",
        "status": "SUCCESS",
        "latency": {"total_ms": 12.5},
        "prediction": {"annualized_pct": 18.5, "risk_tier": "Moderate"}
    }
    saved = manager.save_action(event)
    assert saved is True
    
    recent = manager.get_recent_actions(limit=5)
    assert len(recent) > 0
    assert any(r.get("action_type") == "TEST_ACTION" for r in recent)


def test_telemetry_tracker():
    tracker = TelemetryTracker(batch_size=2, flush_interval_sec=0.2)
    tracker.track(
        action_type="TEST_TELEMETRY",
        ticker="TSLA",
        status="SUCCESS",
        latency_ms=15.2,
        prediction={"annualized_pct": 24.5, "risk_tier": "High Volatility"}
    )
    # Give background thread a short moment to process
    time.sleep(0.4)
    history = tracker.get_recent_history(limit=10)
    assert len(history) > 0
    
    # Verify financial Date/Day/Time format compliance
    latest = history[0]
    assert "financial_timestamp" in latest
    assert "trade_date" in latest
    assert "trade_day" in latest
    assert "market_time_utc" in latest
    assert "fix_transact_time" in latest
    assert "epoch_ms" in latest
    assert "UTC" in latest["financial_timestamp"]
    tracker.shutdown()


def test_api_history_endpoint():
    client = app.test_client()
    res = client.get("/api/history?limit=10")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    assert "history" in data


def test_api_log_action_endpoint():
    client = app.test_client()
    payload = {
        "action_type": "TEST_UI_INTERACTION",
        "ticker": "NVDA",
        "metadata": {"zoom_level": 1.5}
    }
    res = client.post("/api/log-action", json=payload)
    assert res.status_code == 200
    assert res.get_json()["status"] == "logged"

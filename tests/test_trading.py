"""
tests/test_trading.py
---------------------
Unit tests for volatility-targeted position sizing, signal generation,
walk-forward backtesting, RiskManager circuit breakers, PaperBroker/AlpacaBroker,
order execution, and /api/backtest + /api/trade/* endpoints.
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import pytest

from src.volatility_prediction.trading import (
    compute_position_size,
    generate_trading_signal,
    backtest_volatility_strategy,
    stress_test_strategy,
    RiskLimits,
    RiskManager,
    PaperBroker,
    AlpacaBroker,
    execute_volatility_trade,
)
from live_prediction.live_app import app as live_app


def test_compute_position_size_scales_inversely_with_vol():
    assert compute_position_size(0.15, target_vol=0.15) == 1.0
    assert compute_position_size(0.30, target_vol=0.15) == 0.5
    assert compute_position_size(0.05, target_vol=0.15, max_weight=1.5) == 1.5


def test_compute_position_size_handles_invalid_inputs():
    assert compute_position_size(0.0, target_vol=0.15, min_weight=0.1) == 0.1
    assert compute_position_size(float("nan"), target_vol=0.15, min_weight=0.0) == 0.0
    with pytest.raises(ValueError):
        compute_position_size(0.15, target_vol=-0.1)


def test_generate_trading_signal_regimes():
    high_sig = generate_trading_signal(predicted_vol=0.28, current_vol=0.24)
    assert high_sig["action"] == "DEFENSIVE_REDUCE"
    assert high_sig["target_weight"] < 1.0
    assert high_sig["stop_loss_pct"] > 0.0
    assert high_sig["take_profit_pct"] > high_sig["stop_loss_pct"]

    low_sig = generate_trading_signal(predicted_vol=0.10, current_vol=0.12)
    assert low_sig["action"] == "RISK_ON_TARGET"
    assert low_sig["target_weight"] == 1.5


def test_backtest_volatility_strategy_next_bar_and_costs():
    df = pd.DataFrame({
        "Returns": [0.01, 0.02, -0.01, 0.015, 0.005],
        "Volatility": [0.12, 0.13, 0.25, 0.16, 0.14],
    })
    preds = [0.15, 0.15, 0.30, 0.15, 0.15]

    zero_cost = backtest_volatility_strategy(df, preds, target_vol=0.15, transaction_cost_bps=0.0)
    with_cost = backtest_volatility_strategy(df, preds, target_vol=0.15, transaction_cost_bps=10.0)

    assert zero_cost["num_periods"] == 4
    assert with_cost["strategy"]["total_return_pct"] < zero_cost["strategy"]["total_return_pct"]
    assert "sharpe_ratio" in with_cost["strategy"]
    assert "max_drawdown_pct" in with_cost["benchmark_buy_hold"]


def test_risk_manager_circuit_breakers():
    rm = RiskManager(RiskLimits(
        max_leverage=1.0,
        max_order_notional=10000.0,
        max_daily_loss_pct=2.0,
        max_drawdown_pct=10.0,
        max_data_age_sec=60.0,
        allowed_tickers=["SPY", "AAPL"],
    ))

    # Approved & capped to max_order_notional
    ok = rm.evaluate_order("SPY", "buy", 15000.0, account_equity=100000.0)
    assert ok.approved and ok.adjusted_notional == 10000.0

    # Disallowed ticker
    bad_ticker = rm.evaluate_order("TSLA", "buy", 1000.0, account_equity=100000.0)
    assert not bad_ticker.approved

    # Daily loss breaker
    loss_halt = rm.evaluate_order("SPY", "buy", 1000.0, account_equity=100000.0, daily_pnl_pct=-2.5)
    assert not loss_halt.approved

    # Drawdown breaker
    dd_halt = rm.evaluate_order("SPY", "buy", 1000.0, account_equity=100000.0, current_drawdown_pct=-11.0)
    assert not dd_halt.approved

    # Stale data guard
    stale = rm.evaluate_order("SPY", "buy", 1000.0, account_equity=100000.0, data_timestamp_epoch=time.time() - 120.0)
    assert not stale.approved

    # Kill switch
    rm.set_kill_switch(True)
    halted = rm.evaluate_order("SPY", "buy", 1000.0, account_equity=100000.0)
    assert not halted.approved


def test_paper_broker_and_executor():
    broker = PaperBroker(initial_equity=100000.0)
    rm = RiskManager(RiskLimits(max_leverage=1.0, max_order_notional=50000.0))

    res = execute_volatility_trade(
        ticker="SPY",
        predicted_vol=0.30,  # weight = 0.15 / 0.30 = 0.5 -> $50,000 target
        current_vol=0.25,
        current_price=500.0,
        target_vol=0.15,
        broker=broker,
        risk_manager=rm,
    )
    assert res["executed"] is True
    assert res["order"]["side"] == "buy"
    assert res["order"]["notional"] == 50000.0
    assert res["position"]["qty"] == 100.0


def test_alpaca_live_url_requires_explicit_flag(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
    monkeypatch.setenv("ALPACA_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    with pytest.raises(RuntimeError, match="LIVE_TRADING_ENABLED"):
        AlpacaBroker()


def test_api_backtest_and_trade_endpoints(monkeypatch):
    import live_prediction.live_app as la
    monkeypatch.setattr(la, "broker_client", PaperBroker())
    live_app.config["TESTING"] = True
    with live_app.test_client() as client:
        bt_resp = client.get("/api/backtest?target_vol=0.15&cost_bps=5")
        assert bt_resp.status_code == 200
        assert bt_resp.get_json()["status"] == "success"

        stress_resp = client.get("/api/backtest?stress=true")
        assert stress_resp.status_code == 200
        assert "overall" in stress_resp.get_json()["stress_test"]

        ready_resp = client.get("/api/trade/readiness")
        assert ready_resp.status_code == 200
        ready_data = ready_resp.get_json()
        assert ready_data["ready_for_paper_trading"] is True
        assert ready_data["ready_for_real_money"] is False

        status_resp = client.get("/api/trade/status")
        assert status_resp.status_code == 200
        assert status_resp.get_json()["account"]["mode"] == "paper"

        ks_on = client.post("/api/trade/kill-switch", json={"active": True})
        assert ks_on.status_code == 200
        assert ks_on.get_json()["kill_switch"] is True

        ks_off = client.post("/api/trade/kill-switch", json={"active": False})
        assert ks_off.status_code == 200
        assert ks_off.get_json()["kill_switch"] is False

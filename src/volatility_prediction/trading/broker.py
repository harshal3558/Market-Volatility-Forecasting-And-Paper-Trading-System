"""
broker.py
---------
Broker execution abstraction supporting:
  - PaperBroker: Local simulated paper-trading account (safe default)
  - AlpacaBroker: Official Alpaca Trading REST API (paper or live URL)
"""

import os
import json
import uuid
import time
import urllib.request
import urllib.error
from abc import ABC, abstractmethod
from typing import Dict, Any


class BrokerClient(ABC):
    """Abstract interface for order execution and account state."""

    @abstractmethod
    def get_account(self) -> Dict[str, Any]:
        """Return equity, cash, daily_pnl_pct, and drawdown_pct."""

    @abstractmethod
    def get_position(self, ticker: str) -> Dict[str, Any]:
        """Return current qty and market_value for ticker."""

    @abstractmethod
    def submit_order(self, ticker: str, side: str, notional: float, price: float) -> Dict[str, Any]:
        """Submit a market order by dollar notional."""

    @abstractmethod
    def cancel_all_orders(self) -> Dict[str, Any]:
        """Cancel all open orders."""

    @abstractmethod
    def get_market_clock(self) -> Dict[str, Any]:
        """Return market open/closed status."""


class PaperBroker(BrokerClient):
    """In-memory paper-trading broker for safe simulation and testing."""

    def __init__(self, initial_equity: float = 100_000.0):
        self.initial_equity = float(initial_equity)
        self.cash = float(initial_equity)
        self.positions: Dict[str, Dict[str, float]] = {}
        self.orders: list = []

    def get_account(self) -> Dict[str, Any]:
        pos_val = sum(p["qty"] * p["avg_price"] for p in self.positions.values())
        equity = self.cash + pos_val
        pnl_pct = ((equity - self.initial_equity) / self.initial_equity) * 100.0
        return {
            "mode": "paper",
            "equity": round(equity, 2),
            "cash": round(self.cash, 2),
            "daily_pnl_pct": round(pnl_pct, 4),
            "drawdown_pct": round(min(0.0, pnl_pct), 4),
        }

    def get_position(self, ticker: str) -> Dict[str, Any]:
        t = ticker.upper()
        pos = self.positions.get(t, {"qty": 0.0, "avg_price": 0.0})
        return {
            "ticker": t,
            "qty": round(pos["qty"], 6),
            "market_value": round(pos["qty"] * pos["avg_price"], 2),
        }

    def submit_order(self, ticker: str, side: str, notional: float, price: float) -> Dict[str, Any]:
        t = ticker.upper()
        side_l = side.lower()
        if side_l not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if price <= 0 or notional <= 0:
            raise ValueError("price and notional must be positive")

        qty = round(notional / price, 6)
        pos = self.positions.setdefault(t, {"qty": 0.0, "avg_price": price})

        if side_l == "buy":
            if notional > self.cash:
                raise ValueError("Insufficient paper cash for buy order")
            total_cost = pos["qty"] * pos["avg_price"] + notional
            pos["qty"] += qty
            pos["avg_price"] = total_cost / pos["qty"] if pos["qty"] > 0 else price
            self.cash -= notional
        else:
            sell_qty = min(qty, pos["qty"])
            if sell_qty <= 0:
                raise ValueError(f"No {t} position available to sell")
            proceeds = sell_qty * price
            pos["qty"] -= sell_qty
            self.cash += proceeds
            qty = round(sell_qty, 6)
            notional = round(proceeds, 2)

        order = {
            "order_id": str(uuid.uuid4()),
            "mode": "paper",
            "ticker": t,
            "side": side_l,
            "notional": round(notional, 2),
            "filled_qty": qty,
            "fill_price": round(price, 4),
            "status": "filled",
            "timestamp": time.time(),
        }
        self.orders.append(order)
        return order

    def cancel_all_orders(self) -> Dict[str, Any]:
        return {"mode": "paper", "cancelled": 0, "status": "ok"}

    def get_market_clock(self) -> Dict[str, Any]:
        return {"mode": "paper", "is_open": True}


class AlpacaBroker(BrokerClient):
    """
    Alpaca Trading REST API adapter.
    Requires ALPACA_API_KEY and ALPACA_SECRET_KEY.
    Live trading endpoint (api.alpaca.markets) is blocked unless LIVE_TRADING_ENABLED=true.
    """

    def __init__(self):
        self.api_key = os.getenv("ALPACA_API_KEY", "").strip()
        self.secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
        self.base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets").rstrip("/")
        self.live_enabled = os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true"

        if not self.api_key or not self.secret_key:
            raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set.")
        if "paper-api" not in self.base_url and not self.live_enabled:
            raise RuntimeError("Live Alpaca URL blocked: set LIVE_TRADING_ENABLED=true to enable live orders.")

    def _request(self, method: str, path: str, payload: Dict[str, Any] = None) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "APCA-API-KEY-ID": self.api_key,
                "APCA-API-SECRET-KEY": self.secret_key,
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Alpaca API error {e.code}: {body}") from e

    def get_account(self) -> Dict[str, Any]:
        acc = self._request("GET", "/v2/account")
        equity = float(acc.get("equity", 0.0))
        last_eq = float(acc.get("last_equity", equity) or equity)
        daily_pnl = ((equity - last_eq) / last_eq * 100.0) if last_eq > 0 else 0.0
        return {
            "mode": "alpaca_live" if "paper-api" not in self.base_url else "alpaca_paper",
            "equity": round(equity, 2),
            "cash": round(float(acc.get("cash", 0.0)), 2),
            "daily_pnl_pct": round(daily_pnl, 4),
            "drawdown_pct": round(min(0.0, daily_pnl), 4),
        }

    def get_position(self, ticker: str) -> Dict[str, Any]:
        t = ticker.upper()
        try:
            pos = self._request("GET", f"/v2/positions/{t}")
            return {
                "ticker": t,
                "qty": float(pos.get("qty", 0.0)),
                "market_value": float(pos.get("market_value", 0.0)),
            }
        except RuntimeError as e:
            if "404" in str(e):
                return {"ticker": t, "qty": 0.0, "market_value": 0.0}
            raise

    def submit_order(self, ticker: str, side: str, notional: float, price: float) -> Dict[str, Any]:
        payload = {
            "symbol": ticker.upper(),
            "notional": str(round(float(notional), 2)),
            "side": side.lower(),
            "type": "market",
            "time_in_force": "day",
        }
        order = self._request("POST", "/v2/orders", payload=payload)
        return {
            "order_id": order.get("id"),
            "mode": "alpaca_live" if "paper-api" not in self.base_url else "alpaca_paper",
            "ticker": ticker.upper(),
            "side": side.lower(),
            "notional": round(float(notional), 2),
            "status": order.get("status", "submitted"),
        }

    def cancel_all_orders(self) -> Dict[str, Any]:
        self._request("DELETE", "/v2/orders")
        return {"mode": "alpaca", "status": "cancelled_all"}

    def get_market_clock(self) -> Dict[str, Any]:
        clock = self._request("GET", "/v2/clock")
        return {
            "mode": "alpaca",
            "is_open": bool(clock.get("is_open", False)),
            "next_open": clock.get("next_open"),
            "next_close": clock.get("next_close"),
        }


def get_broker_client() -> BrokerClient:
    """Factory returning AlpacaBroker if configured, else safe PaperBroker."""
    if os.getenv("ALPACA_API_KEY", "").strip() and os.getenv("ALPACA_SECRET_KEY", "").strip():
        return AlpacaBroker()
    return PaperBroker()

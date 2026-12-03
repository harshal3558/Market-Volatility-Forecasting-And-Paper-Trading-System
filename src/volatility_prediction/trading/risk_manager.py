"""
risk_manager.py
---------------
Pre-trade risk controls, position/notional limits, stale-data guards,
and emergency kill-switch / drawdown circuit breakers.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List


@dataclass
class RiskLimits:
    max_leverage: float = float(os.getenv("MAX_LEVERAGE", "1.0"))
    max_order_notional: float = float(os.getenv("MAX_ORDER_NOTIONAL", "10000.0"))
    max_daily_loss_pct: float = float(os.getenv("MAX_DAILY_LOSS_PCT", "2.0"))
    max_drawdown_pct: float = float(os.getenv("MAX_DRAWDOWN_PCT", "10.0"))
    max_data_age_sec: float = float(os.getenv("MAX_DATA_AGE_SEC", "300.0"))
    allowed_tickers: Optional[List[str]] = None


@dataclass
class RiskCheckResult:
    approved: bool
    reason: str
    adjusted_notional: float = 0.0
    checks: Dict[str, bool] = field(default_factory=dict)


class RiskManager:
    """
    Enforces hard pre-trade risk limits before any order reaches a broker.
    """

    def __init__(self, limits: Optional[RiskLimits] = None):
        self.limits = limits or RiskLimits()
        self.kill_switch: bool = os.getenv("KILL_SWITCH", "false").lower() == "true"

    def set_kill_switch(self, active: bool) -> bool:
        self.kill_switch = bool(active)
        return self.kill_switch

    def evaluate_order(
        self,
        ticker: str,
        side: str,
        order_notional: float,
        account_equity: float,
        daily_pnl_pct: float = 0.0,
        current_drawdown_pct: float = 0.0,
        data_timestamp_epoch: Optional[float] = None,
    ) -> RiskCheckResult:
        checks: Dict[str, bool] = {}

        # 1. Emergency Kill Switch
        checks["kill_switch_clear"] = not self.kill_switch
        if self.kill_switch:
            return RiskCheckResult(False, "Kill switch is ACTIVE. All trading halted.", checks=checks)

        # 2. Ticker Allowlist (if configured)
        clean_ticker = ticker.strip().upper()
        if self.limits.allowed_tickers is not None:
            allowed = clean_ticker in {t.upper() for t in self.limits.allowed_tickers}
            checks["ticker_allowed"] = allowed
            if not allowed:
                return RiskCheckResult(False, f"Ticker {clean_ticker} is not in allowed_tickers.", checks=checks)
        else:
            checks["ticker_allowed"] = True

        # 3. Daily Loss Circuit Breaker
        checks["daily_loss_ok"] = daily_pnl_pct > -abs(self.limits.max_daily_loss_pct)
        if not checks["daily_loss_ok"]:
            return RiskCheckResult(
                False,
                f"Daily loss ({daily_pnl_pct:.2f}%) breached limit (-{self.limits.max_daily_loss_pct:.2f}%).",
                checks=checks,
            )

        # 4. Max Drawdown Circuit Breaker
        checks["drawdown_ok"] = current_drawdown_pct > -abs(self.limits.max_drawdown_pct)
        if not checks["drawdown_ok"]:
            return RiskCheckResult(
                False,
                f"Account drawdown ({current_drawdown_pct:.2f}%) breached limit (-{self.limits.max_drawdown_pct:.2f}%).",
                checks=checks,
            )

        # 5. Stale Market Data Guard
        if data_timestamp_epoch is not None:
            age = max(0.0, time.time() - float(data_timestamp_epoch))
            checks["data_fresh"] = age <= self.limits.max_data_age_sec
            if not checks["data_fresh"]:
                return RiskCheckResult(
                    False,
                    f"Market data is stale ({age:.1f}s > {self.limits.max_data_age_sec:.1f}s).",
                    checks=checks,
                )
        else:
            checks["data_fresh"] = True

        # 6. Equity & Order Notional Checks
        checks["valid_equity"] = account_equity > 0
        if not checks["valid_equity"]:
            return RiskCheckResult(False, "Account equity must be positive.", checks=checks)

        abs_notional = abs(float(order_notional))
        checks["positive_notional"] = abs_notional > 0
        if not checks["positive_notional"]:
            return RiskCheckResult(False, "Order notional is zero; no trade needed.", checks=checks)

        max_allowed = min(self.limits.max_order_notional, account_equity * self.limits.max_leverage)
        adjusted = min(abs_notional, max_allowed)
        checks["within_notional_cap"] = abs_notional <= max_allowed

        return RiskCheckResult(
            approved=True,
            reason="Approved" if checks["within_notional_cap"] else f"Approved (capped to ${adjusted:,.2f})",
            adjusted_notional=round(adjusted, 2),
            checks=checks,
        )

    def status(self) -> Dict[str, Any]:
        return {
            "kill_switch": self.kill_switch,
            "max_leverage": self.limits.max_leverage,
            "max_order_notional": self.limits.max_order_notional,
            "max_daily_loss_pct": self.limits.max_daily_loss_pct,
            "max_drawdown_pct": self.limits.max_drawdown_pct,
            "max_data_age_sec": self.limits.max_data_age_sec,
        }

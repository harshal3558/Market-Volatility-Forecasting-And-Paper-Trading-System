"""
executor.py
-----------
End-to-end volatility-targeted trade execution & audit logging.
Connects prediction signals -> RiskManager -> BrokerClient.
"""

import time
from typing import Dict, Any, Optional

from src.volatility_prediction.trading.strategy import generate_trading_signal
from src.volatility_prediction.trading.risk_manager import RiskManager
from src.volatility_prediction.trading.broker import BrokerClient, get_broker_client


def execute_volatility_trade(
    ticker: str,
    predicted_vol: float,
    current_vol: float,
    current_price: float,
    daily_return: float = 0.0,
    target_vol: float = 0.15,
    broker: Optional[BrokerClient] = None,
    risk_manager: Optional[RiskManager] = None,
    data_timestamp_epoch: Optional[float] = None,
    min_rebalance_notional: float = 100.0,
) -> Dict[str, Any]:
    """
    Compute target position from volatility forecast, validate against RiskManager,
    and submit rebalancing order to the broker if delta exceeds min_rebalance_notional.
    """
    broker = broker or get_broker_client()
    risk_manager = risk_manager or RiskManager()

    signal = generate_trading_signal(
        predicted_vol=predicted_vol,
        current_vol=current_vol,
        daily_return=daily_return,
        target_vol=target_vol,
        max_leverage=risk_manager.limits.max_leverage,
    )

    account = broker.get_account()
    position = broker.get_position(ticker)

    equity = float(account["equity"])
    current_value = float(position["market_value"])
    target_value = equity * float(signal["target_weight"])
    delta_notional = target_value - current_value

    if abs(delta_notional) < min_rebalance_notional:
        return {
            "executed": False,
            "reason": f"Rebalance delta (${abs(delta_notional):,.2f}) below threshold (${min_rebalance_notional:,.2f}).",
            "signal": signal,
            "account": account,
            "position": position,
            "order": None,
        }

    side = "buy" if delta_notional > 0 else "sell"
    risk_res = risk_manager.evaluate_order(
        ticker=ticker,
        side=side,
        order_notional=abs(delta_notional),
        account_equity=equity,
        daily_pnl_pct=float(account.get("daily_pnl_pct", 0.0)),
        current_drawdown_pct=float(account.get("drawdown_pct", 0.0)),
        data_timestamp_epoch=data_timestamp_epoch if data_timestamp_epoch is not None else time.time(),
    )

    if not risk_res.approved:
        return {
            "executed": False,
            "reason": risk_res.reason,
            "risk_checks": risk_res.checks,
            "signal": signal,
            "account": account,
            "position": position,
            "order": None,
        }

    order = broker.submit_order(
        ticker=ticker,
        side=side,
        notional=risk_res.adjusted_notional,
        price=float(current_price),
    )

    return {
        "executed": True,
        "reason": risk_res.reason,
        "risk_checks": risk_res.checks,
        "signal": signal,
        "account": broker.get_account(),
        "position": broker.get_position(ticker),
        "order": order,
    }

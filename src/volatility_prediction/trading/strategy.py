"""
strategy.py
-----------
Volatility-targeted position sizing, regime signal generation, and walk-forward
backtesting engine built on top of the volatility prediction pipeline.

Note: Intended for quantitative research and paper-trading evaluation only.
"""

from typing import Dict, Any, Sequence
import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


def compute_position_size(
    predicted_vol: float,
    target_vol: float = 0.15,
    min_weight: float = 0.0,
    max_weight: float = 1.5,
) -> float:
    """
    Compute volatility-targeted portfolio weight:
        weight = clip(target_vol / predicted_vol, min_weight, max_weight)
    """
    if not np.isfinite(predicted_vol) or predicted_vol <= 1e-6:
        return round(float(min_weight), 4)
    if not np.isfinite(target_vol) or target_vol <= 0:
        raise ValueError("target_vol must be a positive finite number.")
    raw_weight = target_vol / float(predicted_vol)
    clipped = float(np.clip(raw_weight, min_weight, max_weight))
    return round(clipped, 4)


def generate_trading_signal(
    predicted_vol: float,
    current_vol: float,
    daily_return: float = 0.0,
    target_vol: float = 0.15,
    max_leverage: float = 1.5,
) -> Dict[str, Any]:
    """
    Translate a volatility forecast into an actionable paper-trading signal,
    position size, and volatility-adjusted risk bounds.
    """
    pred_vol = float(predicted_vol)
    curr_vol = float(current_vol) if np.isfinite(current_vol) and current_vol > 0 else pred_vol
    vol_delta = pred_vol - curr_vol

    weight = compute_position_size(
        predicted_vol=pred_vol,
        target_vol=target_vol,
        min_weight=0.0,
        max_weight=max_leverage,
    )

    if pred_vol >= 0.25:
        action = "DEFENSIVE_REDUCE"
        regime = "High Volatility"
        rationale = "Forecasted volatility exceeds 25%; scale down equity exposure."
    elif vol_delta > 0.015:
        action = "TRIM_EXPOSURE"
        regime = "Expanding Volatility"
        rationale = "Volatility is forecasted to expand; trim position size toward target risk."
    elif pred_vol <= 0.14 and vol_delta <= 0.0:
        action = "RISK_ON_TARGET"
        regime = "Low / Contracting Volatility"
        rationale = "Calm/contracting volatility allows full or leveraged target-vol allocation."
    else:
        action = "HOLD_TARGET_VOL"
        regime = "Moderate Volatility"
        rationale = "Maintain volatility-targeted allocation."

    # Daily sigma = annualized_vol / sqrt(252)
    daily_sigma = float(max(pred_vol / np.sqrt(TRADING_DAYS_PER_YEAR), 1e-4))
    stop_loss_pct = round(2.0 * daily_sigma * 100.0, 2)
    take_profit_pct = round(3.0 * daily_sigma * 100.0, 2)

    return {
        "action": action,
        "regime": regime,
        "target_weight": weight,
        "target_allocation_pct": round(weight * 100.0, 1),
        "predicted_vol_pct": round(pred_vol * 100.0, 2),
        "current_vol_pct": round(curr_vol * 100.0, 2),
        "vol_delta_pct": round(vol_delta * 100.0, 2),
        "daily_sigma_pct": round(daily_sigma * 100.0, 2),
        "stop_loss_pct": stop_loss_pct,
        "take_profit_pct": take_profit_pct,
        "last_return_pct": round(float(daily_return) * 100.0, 2) if np.isfinite(daily_return) else 0.0,
        "rationale": rationale,
    }


def _perf_stats(returns: np.ndarray) -> Dict[str, float]:
    """Compute annualized return, vol, Sharpe, Sortino, and max drawdown from daily returns."""
    if len(returns) == 0:
        return {
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "annualized_vol_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar_ratio": 0.0,
        }

    equity = np.cumprod(1.0 + returns)
    total_return = float(equity[-1] - 1.0)
    n = len(returns)
    ann_return = float((equity[-1] ** (TRADING_DAYS_PER_YEAR / n)) - 1.0) if equity[-1] > 0 else -1.0
    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n > 1 else 0.0

    sharpe = float((np.mean(returns) / np.std(returns, ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n > 1 and np.std(returns, ddof=1) > 1e-12 else 0.0
    downside = returns[returns < 0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = float((np.mean(returns) / downside_std) * np.sqrt(TRADING_DAYS_PER_YEAR)) if downside_std > 1e-12 else 0.0

    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity / running_max) - 1.0
    max_dd = float(np.min(drawdowns))
    calmar = float(ann_return / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    return {
        "total_return_pct": round(total_return * 100.0, 2),
        "annualized_return_pct": round(ann_return * 100.0, 2),
        "annualized_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar_ratio": round(calmar, 3),
    }


def backtest_volatility_strategy(
    df: pd.DataFrame,
    predicted_vols: Sequence[float],
    target_vol: float = 0.15,
    max_leverage: float = 1.5,
    transaction_cost_bps: float = 5.0,
) -> Dict[str, Any]:
    """
    Walk-forward next-bar backtest of a volatility-targeted strategy.

    Signal weight computed at close of day t (from predicted_vols[t]) is applied
    to the return of day t+1 (Returns[t+1]) to prevent lookahead bias.
    """
    if "Returns" not in df.columns:
        raise ValueError("DataFrame must contain a 'Returns' column.")
    if len(df) != len(predicted_vols):
        raise ValueError("Length of df and predicted_vols must match.")
    if len(df) < 2:
        raise ValueError("Need at least 2 rows to run next-bar backtest.")

    raw_returns = pd.to_numeric(df["Returns"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    preds = np.asarray(predicted_vols, dtype=float)

    weights = np.array(
        [
            compute_position_size(p, target_vol=target_vol, min_weight=0.0, max_weight=max_leverage)
            for p in preds
        ],
        dtype=float,
    )

    # Next-bar execution: weight[t] -> return[t+1]
    exec_weights = weights[:-1]
    next_returns = raw_returns[1:]

    # Transaction cost on weight changes (bps = 1e-4)
    prev_weights = np.concatenate([[0.0], exec_weights[:-1]])
    turnover = np.abs(exec_weights - prev_weights)
    cost_rate = float(transaction_cost_bps) * 1e-4
    costs = turnover * cost_rate

    strat_returns = (exec_weights * next_returns) - costs

    strat_stats = _perf_stats(strat_returns)
    bench_stats = _perf_stats(next_returns)

    return {
        "num_periods": int(len(next_returns)),
        "target_vol_pct": round(target_vol * 100.0, 2),
        "max_leverage": float(max_leverage),
        "transaction_cost_bps": float(transaction_cost_bps),
        "avg_weight": round(float(np.mean(exec_weights)), 4),
        "total_turnover": round(float(np.sum(turnover)), 4),
        "strategy": strat_stats,
        "benchmark_buy_hold": bench_stats,
    }


def stress_test_strategy(
    df: pd.DataFrame,
    predicted_vols: Sequence[float],
    target_vol: float = 0.15,
    max_leverage: float = 1.5,
    transaction_cost_bps: float = 5.0,
) -> Dict[str, Any]:
    """
    Evaluate strategy across overall dataset and volatility regimes
    (Low <14%, Moderate 14-22%, High >=22%).
    """
    overall = backtest_volatility_strategy(
        df, predicted_vols, target_vol=target_vol,
        max_leverage=max_leverage, transaction_cost_bps=transaction_cost_bps,
    )

    vols = pd.to_numeric(df.get("Volatility", pd.Series(predicted_vols)), errors="coerce").fillna(0.18).to_numpy(dtype=float)
    preds = np.asarray(predicted_vols, dtype=float)
    regimes = {}
    for label, mask in [
        ("low_vol_lt_14pct", vols < 0.14),
        ("moderate_vol_14_22pct", (vols >= 0.14) & (vols < 0.22)),
        ("high_vol_gte_22pct", vols >= 0.22),
    ]:
        if int(np.sum(mask)) >= 5:
            regimes[label] = backtest_volatility_strategy(
                df.loc[mask].reset_index(drop=True),
                preds[mask],
                target_vol=target_vol,
                max_leverage=max_leverage,
                transaction_cost_bps=transaction_cost_bps,
            )
    return {"overall": overall, "regimes": regimes}

"""
data_collector.py
-----------------
Downloads historical S&P 500 data from Yahoo Finance and engineers
multi-horizon volatility targets + advanced technical features.

Horizons:
    1D  — next 1 trading-day realized volatility
    1W  — next 5 trading-day realized volatility
    1M  — next 21 trading-day realized volatility
    3M  — next 63 trading-day realized volatility
    6M  — next 126 trading-day realized volatility
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

import yfinance as yf

from src.volatility_prediction.logger import logging
from src.volatility_prediction.exception import CustomException

# ── Resolve project root ─────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
)

# ── Horizon definitions ──────────────────────────────────────────────────────
HORIZONS = {
    "1D": 1,
    "1W": 5,
    "1M": 21,
    "3M": 63,
    "6M": 126,
}

ANNUALIZE_FACTOR = np.sqrt(252)


class DataCollector:
    """
    Downloads S&P 500 daily OHLCV data and computes:
    - Technical features (RSI, Bollinger, MACD, ATR, MA ratios)
    - Multi-horizon forward-looking volatility targets
    """

    def __init__(
        self,
        ticker: str = "^GSPC",
        start_date: str = "2005-01-01",
        output_dir: str | None = None,
    ):
        self.ticker = ticker
        self.start_date = start_date
        self.output_dir = output_dir or os.path.join(_PROJECT_ROOT, "artifacts", "data")
        self.output_path = os.path.join(self.output_dir, "sp500_multihorizon.csv")

    def collect(self) -> pd.DataFrame:
        """Download data, engineer features and targets, save to CSV."""
        try:
            logging.info("[DataCollector] Starting data collection for %s", self.ticker)

            # 1. Download daily OHLCV
            df = self._download(self.ticker, self.start_date)
            logging.info("[DataCollector] Downloaded %d raw rows", len(df))

            # 2. Engineer features
            df = self._engineer_features(df)
            logging.info("[DataCollector] Engineered %d feature columns", len(df.columns))

            # 3. Compute multi-horizon targets
            df = self._compute_targets(df)
            logging.info("[DataCollector] Computed targets for horizons: %s", list(HORIZONS.keys()))

            # 4. Drop rows with NaN targets (edges of dataset)
            target_cols = [f"Target_Vol_{h}" for h in HORIZONS]
            before = len(df)
            df = df.dropna(subset=target_cols)
            logging.info(
                "[DataCollector] Dropped %d rows with NaN targets. Final: %d rows",
                before - len(df), len(df)
            )

            # 5. Save
            os.makedirs(self.output_dir, exist_ok=True)
            df.to_csv(self.output_path, index=True)
            logging.info("[DataCollector] Saved dataset to %s", self.output_path)

            return df

        except Exception as e:
            raise CustomException(e, sys)

    # ── Download ──────────────────────────────────────────────────────────────

    @staticmethod
    def _download(ticker: str, start_date: str) -> pd.DataFrame:
        """Download daily OHLCV from Yahoo Finance."""
        end_date = datetime.today().strftime("%Y-%m-%d")
        logging.info(
            "[DataCollector] Downloading %s: %s → %s",
            ticker, start_date, end_date
        )

        df = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )

        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'")

        # Flatten MultiIndex columns if present (yfinance sometimes returns multi-level)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Keep only OHLCV
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df = df.dropna()
        return df

    # ── Feature Engineering ───────────────────────────────────────────────────

    @staticmethod
    def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators and derived features."""
        df = df.copy()

        # ── Basic returns & volatility ────────────────────────────────────────
        df["Returns"] = np.log(df["Close"] / df["Close"].shift(1))
        df["Volatility"] = df["Returns"].rolling(window=21, min_periods=5).std() * ANNUALIZE_FACTOR

        # ── Moving Averages & Ratios ──────────────────────────────────────────
        for w in [5, 10, 21, 50]:
            df[f"MA_{w}"] = df["Close"].rolling(window=w, min_periods=1).mean()
            df[f"MA_{w}_Ratio"] = df["Close"] / df[f"MA_{w}"]

        # ── RSI (Relative Strength Index, 14-day) ─────────────────────────────
        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        df["RSI_14"] = 100 - (100 / (1 + rs))

        # ── Bollinger Bands (20-day, 2 std) ───────────────────────────────────
        bb_ma = df["Close"].rolling(20, min_periods=1).mean()
        bb_std = df["Close"].rolling(20, min_periods=1).std()
        df["BB_Upper"] = bb_ma + 2 * bb_std
        df["BB_Lower"] = bb_ma - 2 * bb_std
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / (bb_ma + 1e-10)
        df["BB_Position"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"] + 1e-10)

        # ── MACD (12, 26, 9) ──────────────────────────────────────────────────
        ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = ema_12 - ema_26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        # ── ATR (Average True Range, 14-day) ──────────────────────────────────
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift(1)).abs()
        low_close = (df["Low"] - df["Close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR_14"] = true_range.rolling(14, min_periods=1).mean()
        df["ATR_Ratio"] = df["ATR_14"] / (df["Close"] + 1e-10)

        # ── Price Range Ratios ────────────────────────────────────────────────
        df["High_Low_Ratio"] = df["High"] / (df["Low"] + 1e-10)
        df["Close_Open_Ratio"] = df["Close"] / (df["Open"] + 1e-10)

        # ── Volume Features ───────────────────────────────────────────────────
        df["Volume_MA_20"] = df["Volume"].rolling(20, min_periods=1).mean()
        df["Volume_Ratio"] = df["Volume"] / (df["Volume_MA_20"] + 1e-10)

        # ── Lag features ──────────────────────────────────────────────────────
        df["Returns_Lag1"] = df["Returns"].shift(1)
        df["Returns_Lag2"] = df["Returns"].shift(2)
        df["Volatility_Lag1"] = df["Volatility"].shift(1)
        df["Volatility_Lag2"] = df["Volatility"].shift(2)

        # ── Realized vol at multiple windows ──────────────────────────────────
        for w in [5, 10, 21, 63]:
            df[f"RealVol_{w}D"] = df["Returns"].rolling(w, min_periods=2).std() * ANNUALIZE_FACTOR

        # Drop rows where basic features are NaN (from initial rolling windows)
        df = df.dropna(subset=["Returns", "Volatility"]).copy()

        return df

    # ── Multi-Horizon Targets ─────────────────────────────────────────────────

    @staticmethod
    def _compute_targets(df: pd.DataFrame) -> pd.DataFrame:
        """Compute forward-looking realized volatility targets for each horizon."""
        df = df.copy()
        returns = df["Returns"]

        for horizon_name, window in HORIZONS.items():
            col_name = f"Target_Vol_{horizon_name}"
            if window == 1:
                # For 1D: absolute return as proxy for daily vol
                df[col_name] = returns.shift(-1).abs() * ANNUALIZE_FACTOR
            else:
                # For longer horizons: std of next N returns, annualized
                df[col_name] = (
                    returns
                    .shift(-1)
                    .rolling(window=window, min_periods=max(2, window // 2))
                    .std()
                    .shift(-(window - 1))
                    * ANNUALIZE_FACTOR
                )

        return df


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    dc = DataCollector()
    df = dc.collect()
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nDate range: {df.index[0]} → {df.index[-1]}")
    print(f"\nTarget stats:")
    for h in HORIZONS:
        col = f"Target_Vol_{h}"
        print(f"  {col}: mean={df[col].mean():.4f}, std={df[col].std():.4f}")

"""
live_fetcher.py
---------------
Fetches real-time OHLCV data from Yahoo Finance for a given stock ticker,
engineers the derived features required by the volatility prediction model,
and computes a GARCH(1,1) baseline volatility for benchmark comparison.

PDF Requirement:
    - Logging for every action (Python logging library)
    - GARCH model benchmark comparison
    - PEP-8 compliant modular code

Feature columns produced (matching training schema):
    Open, High, Low, Close, Volume,
    Returns, Volatility,
    Stock_Market, Inflation, Recession, Interest_Rates
"""

import sys
import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import yfinance as yf

# ── Logging setup (reuse project logger if running inside src, else standalone) ──
try:
    from src.volatility_prediction.logger import logging  # noqa: F811
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    )

# ── Constants ────────────────────────────────────────────────────────────────
# Macro-sentiment defaults (0–100 scale, same as training data).
# These represent a neutral market environment. Replace with live pytrends
# data for dynamic macro sentiment (Phase-2 enhancement).
DEFAULT_MACRO = {
    "Stock_Market": 50.0,
    "Inflation": 45.0,
    "Recession": 30.0,
    "Interest_Rates": 40.0,
}

LOOKBACK_DAYS: int = 7        # calendar days of history to fetch for intraday
VOLATILITY_WINDOW: int = 78   # rolling window for realised volatility (78 periods of 5m = 1 trading day)
ANNUALISE_FACTOR: float = np.sqrt(252 * 78)  # annualisation multiplier for 5m data


class LiveFetcher:
    """
    Fetches and engineers live features for a given stock ticker.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g. 'AAPL', 'TCS.NS', 'BTC-USD').
    lookback_days : int, optional
        Number of calendar days of history to download (default 30).
    """

    def __init__(self, ticker: str, lookback_days: int = LOOKBACK_DAYS) -> None:
        self.ticker = ticker.upper().strip()
        self.lookback_days = lookback_days
        self._raw_df: pd.DataFrame | None = None

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch(self) -> dict:
        """
        Download OHLCV history, engineer all model features, and compute a
        GARCH(1,1) baseline for benchmark comparison.

        Returns
        -------
        dict
            meta      – stock info dict (name, last_price, change_pct, …)
            features  – single-row DataFrame ready for PredictPipeline
            garch_vol – annualised GARCH(1,1) conditional volatility estimate
                        (None if arch package unavailable or computation fails)
        """
        logging.info("[LiveFetcher] Starting live data fetch for ticker: %s", self.ticker)

        df = self._download_history()
        self._raw_df = df

        logging.info(
            "[LiveFetcher] Downloaded %d trading-day rows for %s",
            len(df), self.ticker
        )

        features_row = self._build_feature_row(df)
        logging.info("[LiveFetcher] Feature engineering complete for %s", self.ticker)

        garch_vol = self._compute_garch(df)
        meta = self._build_meta(df)

        # Build chronological history records for visual charting
        history = []
        try:
            hist_df = df.copy()
            hist_df["Returns"] = np.log(hist_df["Close"] / hist_df["Close"].shift(1))
            window = min(VOLATILITY_WINDOW, len(hist_df))
            hist_df["Volatility"] = hist_df["Returns"].rolling(window=window, min_periods=2).std() * ANNUALISE_FACTOR
            hist_df["Volatility"] = hist_df["Volatility"].bfill()

            for idx, row in hist_df.iterrows():
                date_str = idx.strftime("%b %d %H:%M") if hasattr(idx, "strftime") else str(idx)[:16]
                close_val = round(float(row["Close"]), 2)
                vol_val = (
                    round(float(row["Volatility"]) * 100, 2)
                    if not pd.isna(row["Volatility"])
                    else None
                )
                history.append({
                    "date": date_str,
                    "close": close_val,
                    "volatility": vol_val
                })
        except Exception as chart_err:
            logging.warning("[LiveFetcher] Could not compile chart history: %s", chart_err)

        logging.info(
            "[LiveFetcher] Fetch complete — last close: %s, GARCH vol: %s, history pts: %d",
            meta.get("last_price"), garch_vol, len(history)
        )

        return {
            "meta": meta,
            "features": features_row,
            "garch_vol": garch_vol,
            "history": history
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _download_from_alpaca(self) -> pd.DataFrame | None:
        """Fetch 5-minute OHLCV bars from official Alpaca Market Data v2 API if configured."""
        api_key = os.getenv("ALPACA_API_KEY", "").strip()
        secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
        if not api_key or not secret_key or "." in self.ticker or "-" in self.ticker or self.ticker.startswith("^"):
            return None
        try:
            import json
            import urllib.request
            from datetime import timezone

            start_iso = (datetime.now(timezone.utc) - timedelta(days=self.lookback_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
            url = (
                f"https://data.alpaca.markets/v2/stocks/{self.ticker}/bars"
                f"?timeframe=5Min&start={start_iso}&limit=500&feed=iex"
            )
            req = urllib.request.Request(
                url,
                headers={
                    "APCA-API-KEY-ID": api_key,
                    "APCA-API-SECRET-KEY": secret_key,
                },
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            bars = payload.get("bars") or []
            if len(bars) < 10:
                return None
            df = pd.DataFrame(bars).rename(columns={
                "t": "Date", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"
            })
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna()
            logging.info("[LiveFetcher] Loaded %d 5m bars from Alpaca Market Data API for %s", len(df), self.ticker)
            return df
        except Exception as exc:
            logging.warning("[LiveFetcher] Alpaca data fallback to yfinance for %s: %s", self.ticker, exc)
            return None

    def _download_history(self) -> pd.DataFrame:
        """Download OHLCV data from Alpaca Market Data API (if configured), else Yahoo Finance."""
        alpaca_df = self._download_from_alpaca()
        if alpaca_df is not None and not alpaca_df.empty:
            return alpaca_df

        end = datetime.today()
        # For 5m intraday data, yfinance allows max 60 days. We use 7 days to get enough points.
        start = end - timedelta(days=7)

        logging.info(
            "[LiveFetcher] Requesting yfinance intraday data (5m): %s | %s → %s",
            self.ticker,
            start.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
        )

        ticker_obj = yf.Ticker(self.ticker)
        df = ticker_obj.history(
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval="5m",
            auto_adjust=True,
        )

        if df.empty:
            logging.error(
                "[LiveFetcher] No data returned for ticker '%s'", self.ticker
            )
            raise ValueError(
                f"No data returned for ticker '{self.ticker}'. "
                "Verify the symbol (e.g. 'AAPL', 'TCS.NS', 'RELIANCE.NS')."
            )

        # Normalise column names to Title Case
        df = df.rename(columns=str.capitalize)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

        logging.info(
            "[LiveFetcher] Received %d clean OHLCV rows for %s",
            len(df), self.ticker
        )
        return df

    def _build_feature_row(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer rolling features and return the latest single row."""
        df = df.copy()

        # Daily log returns
        df["Returns"] = np.log(df["Close"] / df["Close"].shift(1))
        logging.info("[LiveFetcher] Computed log returns for %s", self.ticker)

        # Realised (historical) volatility — rolling std of log returns, annualised
        window = min(VOLATILITY_WINDOW, len(df))
        df["Volatility"] = df["Returns"].rolling(window=window, min_periods=2).std() * ANNUALISE_FACTOR
        logging.info(
            "[LiveFetcher] Computed %d-day rolling realised volatility for %s",
            window, self.ticker
        )

        # Macro-sentiment features (neutral defaults)
        for col, val in DEFAULT_MACRO.items():
            df[col] = val
        logging.info(
            "[LiveFetcher] Applied macro-sentiment defaults: %s", DEFAULT_MACRO
        )

        # Drop NaN rows produced by rolling / shift operations
        df = df.dropna()

        if df.empty:
            logging.error(
                "[LiveFetcher] Insufficient data after rolling computations for '%s'",
                self.ticker,
            )
            raise ValueError(
                f"Not enough data to compute rolling features for '{self.ticker}'. "
                "Try a ticker with more trading history."
            )

        # Return only the most recent row with the exact columns the model expects
        model_cols = [
            "Open", "High", "Low", "Close", "Volume",
            "Returns", "Volatility",
            "Stock_Market", "Inflation", "Recession", "Interest_Rates",
        ]
        latest = df.iloc[[-1]].reset_index(drop=True)
        logging.info(
            "[LiveFetcher] Returning latest feature row (date index: %d)", len(df) - 1
        )
        return latest[model_cols]

    def _compute_garch(self, df: pd.DataFrame) -> float | None:
        """
        Fit a GARCH(1,1) model on log returns and return the 1-step-ahead
        conditional volatility estimate (annualised), as mandated by the project PDF
        as a benchmark comparison against the ML model.

        Returns None if the arch package is unavailable or fitting fails.
        """
        try:
            from arch import arch_model  # type: ignore

            returns_pct = (
                np.log(df["Close"] / df["Close"].shift(1)).dropna() * 100
            )

            if len(returns_pct) < 10:
                logging.warning(
                    "[LiveFetcher] Too few observations for GARCH on '%s' (%d rows)",
                    self.ticker, len(returns_pct)
                )
                return None

            logging.info(
                "[LiveFetcher] Fitting GARCH(1,1) benchmark on %d returns for %s",
                len(returns_pct), self.ticker
            )

            am = arch_model(returns_pct, vol="Garch", p=1, q=1, rescale=False)
            res = am.fit(disp="off", show_warning=False)

            # Last conditional std in percentage → convert to decimal → annualise
            last_cond_vol_pct = float(res.conditional_volatility.iloc[-1])
            garch_vol_annualised = round((last_cond_vol_pct / 100) * ANNUALISE_FACTOR, 4)

            logging.info(
                "[LiveFetcher] GARCH(1,1) annualised vol for %s: %.4f",
                self.ticker, garch_vol_annualised
            )
            return garch_vol_annualised

        except ImportError:
            logging.warning("[LiveFetcher] 'arch' package not installed — GARCH benchmark skipped.")
            return None
        except Exception as garch_err:
            logging.warning(
                "[LiveFetcher] GARCH fitting failed for '%s': %s",
                self.ticker, garch_err
            )
            return None

    def _build_meta(self, df: pd.DataFrame) -> dict:
        """Return display metadata for the UI."""
        try:
            info = yf.Ticker(self.ticker).fast_info
            name = getattr(info, "long_name", None) or self.ticker
            currency = getattr(info, "currency", "USD")
        except Exception as meta_err:
            logging.warning(
                "[LiveFetcher] Could not fetch ticker metadata: %s", meta_err
            )
            name = self.ticker
            currency = ""

        latest_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else latest_close
        change_pct = round((latest_close - prev_close) / prev_close * 100, 2)

        return {
            "ticker": self.ticker,
            "name": name,
            "currency": currency,
            "last_price": round(latest_close, 2),
            "change_pct": change_pct,
            "data_points": len(df),
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = LiveFetcher("AAPL").fetch()
    print("Meta      :", result["meta"])
    print("GARCH vol :", result["garch_vol"])
    print("Features:\n", result["features"])

# Live Stock Volatility Predictor

A real-time extension of the Volatility-Prediction project that accepts a **stock ticker symbol**, fetches live OHLCV data from Yahoo Finance, and produces an instant ML-powered volatility forecast.

---

## 📁 Module Structure

```
live_prediction/
├── __init__.py          # Package marker
├── live_fetcher.py      # Real-time OHLCV fetcher + feature engineering
├── live_predictor.py    # Wraps existing PredictPipeline + risk classification
├── live_app.py          # Standalone Flask app (port 5001)
├── templates/
│   └── live_home.html   # Dark glassmorphism UI with animated gauge
└── README.md            # This file
```

---

## 🚀 Quick Start

**From the project root** (`Volatility-Prediction/`):

```bash
# Make sure dependencies are installed
pip install -r requirements.txt

# Run the live prediction app
python live_prediction/live_app.py
```

Open your browser at: **http://localhost:5001**

> The main `application.py` continues to run on **port 5000** if needed.

---

## 🌐 Supported Tickers

Any ticker supported by [Yahoo Finance](https://finance.yahoo.com):

| Market        | Examples                          |
|---------------|-----------------------------------|
| US Stocks     | `AAPL`, `TSLA`, `GOOGL`, `NVDA`  |
| Indian Stocks | `RELIANCE.NS`, `TCS.NS`, `INFY.NS` |
| Crypto        | `BTC-USD`, `ETH-USD`              |
| Indices       | `^GSPC`, `^NSEI`                  |
| ETFs          | `SPY`, `QQQ`                      |

---

## 🔌 JSON API

A REST endpoint is also available:

```bash
curl -X POST http://localhost:5001/api/predict \
     -H "Content-Type: application/json" \
     -d '{"ticker": "AAPL"}'
```

**Response:**
```json
{
  "meta": {
    "ticker": "AAPL",
    "name": "Apple Inc.",
    "currency": "USD",
    "last_price": 189.30,
    "change_pct": 0.84,
    "data_points": 28,
    "fetched_at": "2026-09-07 18:00:00"
  },
  "prediction": {
    "predicted_volatility": 0.183,
    "annualized_pct": 18.3,
    "risk_tier": "Moderate",
    "risk_label": "Moderate Volatility — Normal Market Conditions",
    "badge_class": "risk-moderate"
  },
  "features": {
    "Open": 188.5, "High": 190.1, "Low": 187.9, "Close": 189.3,
    "Volume": 52000000, "Returns": 0.0045, "Volatility": 0.183,
    "Stock_Market": 50.0, "Inflation": 45.0, "Recession": 30.0, "Interest_Rates": 40.0
  }
}
```

---

## ⚙️ How It Works

```
User enters ticker
      │
      ▼
LiveFetcher.fetch()
  ├─ yfinance downloads last 30 days OHLCV
  ├─ Computes log returns & 20-day rolling volatility
  └─ Appends neutral macro-sentiment defaults
      │
      ▼
LivePredictor.predict()
  ├─ Loads artifacts/preprocessor.pkl (FeatureEngineering → Scaler)
  ├─ Loads artifacts/model.pkl
  └─ Returns predicted annualised volatility
      │
      ▼
Flask renders result with risk classification
  ├─ < 12%  → Low      (Stable Market)
  ├─ 12–22% → Moderate (Normal Fluctuations)
  └─ > 22%  → High     (Elevated Risk)
```

---

## 📝 Notes

- **Macro features** (`Stock_Market`, `Inflation`, `Recession`, `Interest_Rates`) use fixed neutral defaults (same scale as training data). For dynamic values, integrate `pytrends`.
- **Model artifacts** (`artifacts/model.pkl`, `artifacts/preprocessor.pkl`) must exist. Run the training pipeline first if they are missing.
- Data is fetched fresh on every request — no caching. For production, add Redis caching.

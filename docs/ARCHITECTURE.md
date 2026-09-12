# System Architecture & Wireframe Document
## Project: Financial Volatility Prediction Platform

---

### Document Control
- **Document Version:** 1.0.0
- **Document Purpose:** System Architecture Specification & Wireframe Blueprint
- **Audience:** Solution Architects, Full-Stack Engineers, Product Evaluators

---

## 1. System Architecture Overview

The system employs a **Micro-modular Machine Learning Architecture** separated into four decoupled layers:
1. **Data Ingestion & Transformation Layer** (Batch & Online)
2. **Model Training & Experimentation Layer** (MLflow & DVC)
3. **Model Artifact Repository** (Local / S3 / Cloud Storage)
4. **Dual Inference & Presentation Layer** (Flask Multi-Port Serving)

---

## 2. End-to-End Architecture Flow

```
                                  [DATA SOURCES]
                   ┌──────────────────────────────────────────┐
                   │  • Historical Financial OHLCV Datasets   │
                   │  • Cassandra Database / Astra DB         │
                   │  • Google Trends / Baidu Search Proxies  │
                   │  • Yahoo Finance Live Market Stream      │
                   └────────────────────┬─────────────────────┘
                                        │
                         ┌──────────────┴──────────────┐
                         ▼                             ▼
             [OFFLINE TRAINING STACK]        [ONLINE LIVE ENGINE]
        ┌────────────────────────────────┐ ┌───────────────────────────┐
        │ 1. Data Ingestion              │ │ 1. yfinance Market Pull   │
        │    - train_test_split (80/20)  │ │    - 30d lookback buffer  │
        │ 2. Data Transformation         │ │ 2. Live Feature Engineer  │
        │    - SimpleImputer (median)    │ │    - Rolling Log Returns  │
        │    - StandardScaler            │ │    - Realized Vol (20d)   │
        │ 3. Model Trainer & Evaluator   │ │ 3. Econometric GARCH(1,1) │
        │    - Ridge, RF, XGB, CatBoost  │ │    - Baseline Benchmark   │
        │ 4. MLflow Experiment Tracking  │ └─────────────┬─────────────┘
        │    - Loss curves, R2, RMSE     │               │
        └───────────────┬────────────────┘               │
                        ▼                                │
            [ARTIFACTS STORE: artifacts/]                │
        ┌────────────────────────────────┐               │
        │  • model.pkl (Best Regressor)  │◄──────────────┤
        │  • preprocessor.pkl (Scaler)   │               │
        └───────────────┬────────────────┘               │
                        │                                │
                        └───────────────┬────────────────┘
                                        ▼
                           [SERVING & INFERENCE LAYER]
        ┌──────────────────────────────────────────────────────────────┐
        │  [Port 5000] Static Feature Studio: application.py           │
        │  • Manual OHLCV & macro what-if stress-testing               │
        │  • Immediate scenario assessment                             │
        ├──────────────────────────────────────────────────────────────┤
        │  [Port 5001] Live Volatility Predictor: live_app.py          │
        │  • Single-click ticker search (AAPL, TSLA, RELIANCE.NS)      │
        │  • Real-time stock quote header & day percentage             │
        │  • SVG Dynamic Gauge Chart + Risk Tier Classifications       │
        │  • Latency instrumentation (sub-10ms model inference)       │
        │  • JSON REST API endpoint (POST /api/predict)                │
        └──────────────────────────────────────────────────────────────┘
```

---

## 3. Cloud & Deployment Architecture

```
                    ┌──────────────────────────────────────┐
                    │          INTERNET USERS              │
                    │   (Web Browsers / Algorithmic Bots)  │
                    └──────────────────┬───────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │      Cloudflare / AWS CloudFront     │
                    │      (SSL Termination & CDN Cache)   │
                    └──────────────────┬───────────────────┘
                                       │
                                       ▼
                    ┌──────────────────────────────────────┐
                    │         NGINX Reverse Proxy          │
                    │  • / -> routes to Port 5000          │
                    │  • /live -> routes to Port 5001      │
                    │  • /api -> routes to Port 5001       │
                    └──────────────────┬───────────────────┘
                                       │
         ┌─────────────────────────────┴─────────────────────────────┐
         ▼                                                           ▼
┌─────────────────────────────────┐         ┌─────────────────────────────────┐
│     Docker Container #1         │         │     Docker Container #2         │
│     Gunicorn WSGI (Port 5000)   │         │     Gunicorn WSGI (Port 5001)   │
│     Static Studio Application   │         │     Live Ticker Application     │
└────────────────┬────────────────┘         └────────────────┬────────────────┘
                 │                                           │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                    ┌──────────────────────────────────────┐
                    │       AWS S3 / GCP Storage           │
                    │  • artifacts/ (model.pkl, scaler)    │
                    │  • MLflow Tracking Server Backend    │
                    └──────────────────────────────────────┘
```

---

## 4. UI/UX Wireframe Specifications

### 4.1 Wireframe 1: Live Stock Volatility Predictor (`http://localhost:5001/`)

```
+-----------------------------------------------------------------------------------+
|  [● Live Market Data]                                                            |
|                                                                                   |
|                           STOCK VOLATILITY PREDICTOR                              |
|          Enter any stock ticker to fetch real-time OHLCV data and get an          |
|                 instant ML-powered volatility forecast with risk bands.           |
|                                                                                   |
|  +-----------------------------------------------------------------------------+  |
|  | Stock Ticker Symbol                                                         |  |
|  | [ AAPL, TSLA, RELIANCE.NS, NVDA...                       ] [ ⚡ Predict ]    |  |
|  |                                                                             |  |
|  | Quick picks: [AAPL] [TSLA] [GOOGL] [MSFT] [RELIANCE.NS] [TCS.NS] [NVDA]     |  |
|  +-----------------------------------------------------------------------------+  |
|                                                                                   |
|  RESULTS FOR: Apple Inc. (AAPL · USD)                         $234.50 ▲ +1.15%    |
|  +-----------------------------------------------------------------------------+  |
|  |  +---------------------+   Forecasted Annual Volatility                     |  |
|  |  |      /-----\        |                                                    |  |
|  |  |     / 18.4% \       |   18.42%                                           |  |
|  |  |    |  vol    |      |                                                    |  |
|  |  |     \_______/       |   [● Moderate Volatility — Normal Market]          |  |
|  |  +---------------------+                                                    |  |
|  |  BENCHMARKS: [⚡ Model Latency: 1.84 ms]  [📐 GARCH(1,1) Baseline: 17.95%] |  |
|  +-----------------------------------------------------------------------------+  |
|                                                                                   |
|  +------------------------------------+  +------------------------------------+   |
|  | 📊 LIVE MARKET DATA (OHLCV)        |  | 🕒 FETCH & MODEL INFO              |   |
|  | Open:            $232.10           |  | Ticker:              AAPL          |   |
|  | High:            $235.00           |  | Data Points:         21 days       |   |
|  | Low:             $231.80           |  | Vol Window:          20-day roll   |   |
|  | Close:           $234.50           |  | Model Latency:       1.84 ms       |   |
|  | Volume:          48,210,300        |  | Total Request Time:  342.15 ms     |   |
|  | Daily Return:    +1.03%            |  | GARCH Benchmark:     17.95%        |   |
|  | Realised Vol:    18.12%            |  | Fetched At:          18:25:00      |   |
|  +------------------------------------+  +------------------------------------+   |
+-----------------------------------------------------------------------------------+
```

---

### 4.2 Wireframe 2: Static Scenario Studio (`http://localhost:5000/predictdata`)

```
+-----------------------------------------------------------------------------------+
|  [ Volatility Prediction System ]                       [ Home ]  [ Documentation ]|
|                                                                                   |
|                               MANUAL SCENARIO STUDIO                              |
|           Simulate market price action and macroeconomic search indicators        |
|                                                                                   |
|  +------------------------------------+  +------------------------------------+   |
|  | 📈 PRICE ACTION & VOLATILITY       |  | 🔍 MACRO SEARCH PROXIES (0-100)    |   |
|  | Open Price:        [ 180.50      ] |  | 'Stock Market':      [ 50.0       ] |  |
|  | High Price:        [ 182.00      ] |  | 'Inflation':         [ 45.0       ] |  |
|  | Low Price:         [ 179.80      ] |  | 'Recession':         [ 30.0       ] |  |
|  | Close Price:       [ 181.25      ] |  | 'Interest Rates':    [ 40.0       ] |  |
|  | Volume:            [ 55000000    ] |  +------------------------------------+   |
|  | Daily Return:      [ 0.005       ] |                                           |
|  | Rolling Vol (20d): [ 0.18        ] |                                           |
|  +------------------------------------+                                           |
|                                                                                   |
|                       [ 🚀 PREDICT VOLATILITY NOW ]                               |
|                                                                                   |
|  +-----------------------------------------------------------------------------+  |
|  | PREDICTION RESULT:                                                          |  |
|  | Estimated Forward Volatility: 0.1924 (19.24% Annualized)                     |  |
|  | Risk Tier: Moderate Volatility - Normal Market Conditions                   |  |
|  +-----------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------+
```

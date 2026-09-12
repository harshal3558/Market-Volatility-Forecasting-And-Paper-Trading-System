# High-Level Design (HLD) Document
## Project: Financial Volatility Prediction using Market Signals & Search Trends

---

### Document Control
- **Project Name:** Volatility Prediction Platform
- **Version:** 1.0.0
- **Status:** Approved / Production Ready
- **Domain:** Quantitative Finance, NLP & Applied Machine Learning

---

## 1. Executive Summary & Problem Statement

### 1.1 Problem Statement
In financial markets, estimating volatility is fundamental to derivative pricing, portfolio optimization, margin computation, and risk mitigation (Value at Risk / Expected Shortfall). Traditional models (e.g., historical rolling volatility, standard GARCH) rely exclusively on past price series, frequently lagging sudden market regime shifts.

According to Herbert Simon's behavioral economics theory, market participants make decisions based on available information gathered through active search. Online search volume patterns (such as Google Trends queries for *"Stock Market"*, *"Inflation"*, *"Recession"*, and *"Interest Rates"*) represent public sentiment and collective anxiety, offering predictive signals before volatility manifests in prices.

### 1.2 Solution Vision
This platform provides an end-to-end, dual-serving machine learning solution that:
1. Merges market price dynamics (OHLCV, log returns, realized volatility) with macroeconomic search trend proxies.
2. Evaluates multiple machine learning regressors against an econometric GARCH(1,1) benchmark.
3. Provides both a **Static Scenario Studio** (for what-if manual feature testing) and a **Live Real-Time Predictor** (auto-fetching ticker data via Yahoo Finance with low inference latency).

---

## 2. Scope & Target Personas

### 2.1 In-Scope
- Ingestion of historical price action and search trend proxy features.
- Modular data ingestion, preprocessing, training, and drift monitoring pipelines.
- Multi-model evaluation (Linear, Ridge, Lasso, ElasticNet, Random Forest, SVR, XGBoost, CatBoost).
- Benchmark comparison against econometric GARCH(1,1) conditional volatility.
- Sub-10ms inference latency monitoring for financial serving.
- Dual interactive web user interfaces (Flask-based) and REST API endpoint (`/api/predict`).
- Automated pytest test coverage for code safety, maintainability, and portability.

### 2.2 Out-of-Scope (Future Enhancements)
- Automated high-frequency order routing / direct broker execution.
- Intraday sub-second tick-level order book depth analysis.

### 2.3 User Personas
1. **Quantitative Analyst / Risk Manager**: Assesses market risk bands, stress-tests portfolios, and compares ML forecasts with GARCH baselines.
2. **Algorithmic Trader**: Consumes low-latency volatility predictions via JSON REST API to scale position sizing dynamically.
3. **Retail Investor / Student**: Explores stock market volatility through intuitive, visual gauge dashboards.

---

## 3. High-Level Architecture & Component Flow

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                   DATA SOURCES                                         │
│   • Historical Data Store / Cassandra DB        • Live Market Feed (Yahoo Finance)     │
│   • Google Search Proxies (pytrends)            • Macro Indicators                     │
└───────────────────────────┬─────────────────────────────────┬──────────────────────────┘
                            │                                 │
                            ▼                                 ▼
┌──────────────────────────────────────────────┐  ┌──────────────────────────────────────┐
│           OFFLINE / BATCH PIPELINE           │  │         ONLINE / LIVE ENGINE         │
│  1. Data Ingestion (Split train/test)        │  │  1. LiveFetcher                      │
│  2. Data Transformation (Scaling & Pipeline) │  │     - Pulls live 30d OHLCV           │
│  3. Model Trainer (Evaluation & Tuning)      │  │     - Computes Log Returns & RealVol │
│  4. MLflow Experiment Tracking               │  │     - Fits GARCH(1,1) Baseline       │
│  5. Serialized Artifacts Store               │  │  2. LivePredictor                    │
│     (model.pkl, preprocessor.pkl)            │  │     - Runs inference pipeline        │
│                                              │  │     - Measures execution latency     │
└──────────────────────┬───────────────────────┘  └───────────────────┬──────────────────┘
                       │                                              │
                       └──────────────────────┬───────────────────────┘
                                              ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                     SERVING LAYER                                      │
│   [Port 5000] Static Studio (application.py)    [Port 5001] Live Dashboard (live_app.py)│
│   • Manual OHLCV & Macro Scenario Testing       • Single-click ticker search (AAPL, …) │
│   • Interactive Risk Classification             • Visual Arc Gauge + Benchmark Pills   │
│   • Full Form Input Dashboard                   • JSON REST API (/api/predict)         │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Functional Requirements

| Module | Functional Requirement | Description |
|---|---|---|
| **FR-01** | Data Extraction & Ingestion | Extract raw data, generate train/test splits, and persist raw & partitioned CSV files. |
| **FR-02** | Feature Transformation | Impute missing values, engineer log returns and rolling volatility, scale numeric features using standard preprocessing pipeline. |
| **FR-03** | Multi-Model Evaluation | Train regression candidates, compute $R^2$, RMSE, MAE, select best model, and log metrics to MLflow. |
| **FR-04** | Live Data Acquisition | Accept stock ticker symbol (e.g. `AAPL`, `TSLA`, `RELIANCE.NS`), fetch recent OHLCV history with weekend buffer. |
| **FR-05** | Econometric Benchmarking | Fit a GARCH(1,1) model on returns and compute 1-step-ahead conditional annualized volatility. |
| **FR-06** | Latency Instrumentation | Measure and return precise model inference time (ms) and total roundtrip response time. |
| **FR-07** | Risk Band Categorization | Classify volatility into Low (<12%), Moderate (12%–22%), and High (>22%) with human-readable guidance. |
| **FR-08** | REST API Interface | Expose `POST /api/predict` returning JSON payload with prediction, GARCH benchmark, latency, and metadata. |

---

## 5. Non-Functional Requirements (NFRs)

- **Performance & Latency:** Model inference latency < 10ms; live end-to-end data fetch + prediction < 2.0s under normal network conditions.
- **Portability:** Cross-platform compatibility (Windows, Linux, macOS, Docker containerization).
- **Safety & Error Resilience:** Graceful fallbacks for invalid stock symbols, market closures, missing network connections, or missing optional packages (`arch`).
- **Maintainability & PEP-8:** Strict adherence to PEP-8 standards, type hints, and decoupled modular components.
- **Auditability & Logging:** Timestamped logging of every significant event (data download, scaling, model prediction, exceptions) via custom logger.
- **Testability:** Full pytest test coverage across core routes, pipeline transformers, and live inference endpoints.

---

## 6. Hardware & Software Requirements

### Hardware Requirements
- **Development / Local Host:** Minimum 4-core CPU, 8 GB RAM, 2 GB free disk storage.
- **Production Server / Cloud Instance:** AWS EC2 t3.medium / GCP e2-medium (2 vCPU, 4 GB RAM minimum).

### Software Requirements
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or Debian-based Docker image.
- **Runtime Environment:** Python 3.8 to 3.12 (CPython).
- **Core Libraries:** `pandas`, `numpy`, `scikit-learn`, `yfinance`, `flask`, `arch`, `mlflow`, `pytest`.
- **Containerization:** Docker 20.10+ (optional).

---

## 7. Risks, Assumptions, and Mitigation Strategies

| Risk | Impact | Mitigation Strategy |
|---|---|---|
| **Yahoo Finance API Rate Limiting** | Medium | Implement caching, retry backoff, and informative error messages in UI. |
| **Non-convergence of GARCH(1,1)** | Low | Graceful fallback returning `None` for benchmark while keeping ML prediction intact. |
| **Market Holidays / Missing Trading Days** | Medium | Fetch lookback buffer (30 days + 15 day margin) to ensure sufficient trading rows. |
| **Drift in Macro Search Sentiment** | Low | Implement data drift monitoring module (`model_monitering.py`) to trigger retraining alerts. |

# S&P 500 Volatility ETL Pipeline (Apache Airflow DAG)

## Overview
An enterprise-grade **Extract, Transform, Load (ETL)** pipeline orchestrated using Apache Airflow Directed Acyclic Graphs (DAGs) and TaskFlow API for the **S&P 500 Volatility Prediction Dataset**.

---

## Architecture & Data Flow

```
[ S&P 500 Price (OHLCV) ]  \
                             --> [ Extract Tasks ] --> [ Transform Volatility Features ] --> [ Load to PostgreSQL ]
[ Google Trends Sentiment ] /                                                               (sp500_volatility_data)
```

### DAG Tasks Breakdown:
1. **`extract_sp500_market_data`**: Pulls historical S&P 500 OHLCV data from raw dataset / API.
2. **`extract_macro_trends_data`**: Pulls macroeconomic sentiment signals (*Inflation*, *Recession*, *Stock Market*, *Interest Rates*).
3. **`transform_volatility_data`**:
   - Calculates daily simple returns & log returns.
   - Computes 21-day rolling annualized realized volatility ($\sigma_{\text{annual}} = \sigma_{\text{daily}} \times \sqrt{252}$).
   - Computes Parkinson High-Low volatility estimator.
   - Computes Macro Sentiment Stress Index composite.
   - Calculates High/Low and Close/Open price range ratios.
   - Prepares forward 1-day target volatility.
4. **`load_volatility_data`**:
   - Creates the `sp500_volatility_data` table in PostgreSQL.
   - Performs idempotent upserts keyed on `trade_date`.

---

## Directory Structure
```
etl_pipeline/
├── dags/
│   ├── .airflowignore
│   └── etl_sp500_volatility.py         # Main Airflow DAG using TaskFlow API
├── include/
│   └── transformed_sp500_volatility.csv# Transformed data storage
├── plugins/
├── tests/
│   └── dags/
│       └── test_dag_integrity.py       # DAG validation and syntax tests
├── .dockerignore
├── .env.example
├── airflow_settings.yaml               # Connections & variable definitions
├── docker-compose.yml                  # Local Postgres + Airflow stack
├── Dockerfile                          # Airflow custom image definition
├── main.py                             # Standalone local ETL runner
├── packages.txt                        # OS packages
├── requirements.txt                    # Python dependencies
└── README.md
```

---

## Quickstart Guide

### Option 1: Running with Docker Compose (Full Airflow Stack)
```bash
cd etl_pipeline

# 1. Start Postgres and Airflow webserver + scheduler
docker-compose up -d

# 2. Access the Airflow Web UI
# URL: http://localhost:8080
# Username: airflow
# Password: airflow

# 3. Unpause and trigger 'sp500_volatility_etl_pipeline'
```

### Option 2: Running Standalone ETL without Docker
```bash
cd etl_pipeline
python main.py
```

---

## PostgreSQL Database Schema
```sql
CREATE TABLE IF NOT EXISTS sp500_volatility_data (
    id SERIAL PRIMARY KEY,
    trade_date DATE NOT NULL UNIQUE,
    open_price FLOAT,
    high_price FLOAT,
    low_price FLOAT,
    close_price FLOAT,
    volume BIGINT,
    daily_return FLOAT,
    realized_volatility FLOAT,
    parkinson_volatility FLOAT,
    stock_market_trend FLOAT,
    inflation_trend FLOAT,
    recession_trend FLOAT,
    interest_rates_trend FLOAT,
    macro_stress_index FLOAT,
    target_volatility FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

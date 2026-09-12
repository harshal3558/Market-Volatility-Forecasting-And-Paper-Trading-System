# Low-Level Design (LLD) Document
## Project: Financial Volatility Prediction using Market Signals & Search Trends

---

### Document Control
- **Document Version:** 1.0.0
- **Target Audience:** Engineering Team, Quant Researchers, MLOps Engineers
- **Status:** Approved

---

## 1. Class & Component Design

The platform is structured into decoupled, modular packages within `src/volatility_prediction/` and `live_prediction/`.

```
src/volatility_prediction/
├── components/
│   ├── data_ingestion.py        ──> class DataIngestion
│   ├── data_transformation.py   ──> class DataTransformation
│   ├── model_trainer.py         ──> class ModelTrainer
│   └── model_monitering.py      ──> class ModelMonitoring
└── pipelines/
    ├── training_pipeline.py     ──> Orchestrates DataIngestion -> DataTransformation -> ModelTrainer
    └── prediction_pipeline.py   ──> class CustomData, class PredictPipeline

live_prediction/
├── live_fetcher.py              ──> class LiveFetcher
├── live_predictor.py            ──> class LivePredictor
└── live_app.py                  ──> Flask Server & REST Handler
```

---

## 2. Detailed Module Specifications

### 2.1 Data Ingestion (`data_ingestion.py`)
- **Class:** `DataIngestionConfig`
  - Attributes:
    - `train_data_path: str` (Default: `artifacts/train.csv`)
    - `test_data_path: str` (Default: `artifacts/test.csv`)
    - `raw_data_path: str` (Default: `artifacts/data.csv`)
- **Class:** `DataIngestion`
  - Method: `initiate_data_ingestion() -> tuple[str, str]`
    - Reads raw historical data (`notebook/data/raw.csv` or Cassandra database).
    - Splits data using `train_test_split(test_size=0.2, random_state=42)`.
    - Persists files to `artifacts/` directory.
    - Returns `(train_data_path, test_data_path)`.

---

### 2.2 Data Transformation (`data_transformation.py`)
- **Class:** `DataTransformationConfig`
  - Attributes:
    - `preprocessor_obj_file_path: str` (Default: `artifacts/preprocessor.pkl`)
- **Class:** `DataTransformation`
  - Method: `get_data_transformer_object() -> ColumnTransformer`
    - Creates numerical pipeline using `SimpleImputer(strategy="median")` and `StandardScaler()`.
  - Method: `initiate_data_transformation(train_path: str, test_path: str) -> tuple[np.ndarray, np.ndarray, str]`
    - Loads train/test CSVs.
    - Target column: `Target_Volatility` (or future realized volatility).
    - Feature columns: `['Open', 'High', 'Low', 'Close', 'Volume', 'Returns', 'Volatility', 'Stock_Market', 'Inflation', 'Recession', 'Interest_Rates']`.
    - Fits preprocessor on train set, transforms both train and test.
    - Serializes preprocessor to `artifacts/preprocessor.pkl`.
    - Returns `(train_arr, test_arr, preprocessor_obj_file_path)`.

---

### 2.3 Model Training & Tracking (`model_trainer.py`)
- **Class:** `ModelTrainerConfig`
  - Attributes:
    - `trained_model_file_path: str` (Default: `artifacts/model.pkl`)
- **Class:** `ModelTrainer`
  - Evaluated Algorithms:
    - Linear Regression, Lasso, Ridge, ElasticNet
    - Random Forest Regressor
    - Support Vector Regressor (SVR)
    - Gradient Boosting Regressor, XGBoost, CatBoost Regressor
  - Method: `initiate_model_trainer(train_array, test_array) -> dict`
    - Splits features and targets: `X_train, y_train, X_test, y_test`.
    - Evaluates all models via `evaluate_models()` from `src.volatility_prediction.utils`.
    - Computes regression accuracy metrics: $R^2$, RMSE, MAE, scale-free MAPE, and Directional Accuracy.
    - Determines candidate with highest $R^2$ score (threshold > 0.60).
    - Logs parameters, metrics ($R^2$, RMSE, MAE, MAPE, Directional Accuracy), and model artifacts to **MLflow**.
    - Saves top-performing model to `artifacts/model.pkl`.
    - Returns evaluation dictionary with model name and scores.

---

### 2.4 Real-Time Prediction Pipeline (`prediction_pipeline.py`)
- **Class:** `CustomData`
  - Attributes: `open`, `high`, `low`, `close`, `volume`, `returns`, `volatility`, `stock_market`, `inflation`, `recession`, `interest_rates`.
  - Method: `get_data_as_data_frame() -> pd.DataFrame`
    - Serializes user input into a single-row DataFrame matching the model training schema.
- **Class:** `PredictPipeline`
  - Method: `predict(features: pd.DataFrame) -> np.ndarray`
    - Loads `artifacts/preprocessor.pkl` and `artifacts/model.pkl`.
    - Scales input features via preprocessor.
    - Computes prediction array using trained model.

---

### 2.5 Live Market Data Engine (`live_fetcher.py`)
- **Class:** `LiveFetcher`
  - `__init__(ticker: str, lookback_days: int = 30) -> None`
  - Method: `fetch() -> dict`
    - Step 1: Downloads 30 trading days of OHLCV history via `yf.Ticker(ticker).history()`.
    - Step 2: Derives daily log returns:
      $$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$
    - Step 3: Derives 20-day annualized realized volatility:
      $$\sigma_{\text{realized}} = \sqrt{252} \cdot \sqrt{\frac{1}{N-1} \sum_{i=1}^N (r_i - \bar{r})^2}$$
    - Step 4: Applies macroeconomic search sentiment proxies (defaults: `Stock_Market: 50.0`, `Inflation: 45.0`, `Recession: 30.0`, `Interest_Rates: 40.0`).
    - Step 5: Fits econometric GARCH(1,1) model on returns:
      $$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$
      Annualized conditional volatility estimate:
      $$\sigma_{\text{GARCH}} = \sqrt{252} \cdot \left(\frac{\sigma_t}{100}\right)$$
    - Returns dictionary:
      ```python
      {
          "meta": {
              "ticker": str, "name": str, "currency": str,
              "last_price": float, "change_pct": float,
              "data_points": int, "fetched_at": str
          },
          "features": pd.DataFrame, # 1-row DataFrame with model features
          "garch_vol": float | None # Annualized conditional volatility
      }
      ```

---

### 2.6 Live Inference & Latency Wrapper (`live_predictor.py`)
- **Class:** `LivePredictor`
  - Method: `predict(features_df: pd.DataFrame) -> dict`
    - Measures high-resolution start time $t_{\text{start}} = \text{perf\_counter}()$.
    - Invokes `self._pipeline.predict(features_df)`.
    - Measures end time $t_{\text{end}} = \text{perf\_counter}()$.
    - Computes latency:
      $$\text{latency\_ms} = \text{round}((t_{\text{end}} - t_{\text{start}}) \times 1000, 2)$$
    - Maps predicted volatility to risk tier:
      - $\sigma < 0.12 \implies \text{Low}$ (Stable market)
      - $0.12 \le \sigma < 0.22 \implies \text{Moderate}$ (Normal dynamics)
      - $\sigma \ge 0.22 \implies \text{High}$ (Elevated risk)
    - Returns structured prediction dictionary.

---

## 3. Data Dictionary & Schemas

| Field Name | Type | Description | Range / Format |
|---|---|---|---|
| `Open` | `float` | Opening price for trading session | $> 0.0$ |
| `High` | `float` | Highest session price | $\ge \text{Open}, \text{Low}, \text{Close}$ |
| `Low` | `float` | Lowest session price | $> 0.0, \le \text{Open}, \text{High}$ |
| `Close` | `float` | Closing / last settlement price | $> 0.0$ |
| `Volume` | `int` | Number of shares/contracts traded | $\ge 0$ |
| `Returns` | `float` | Daily logarithmic return | $-1.0 \le r \le +1.0$ |
| `Volatility` | `float` | 20-day rolling annualized standard deviation | $0.0 \le \sigma \le 5.0$ |
| `Stock_Market` | `float` | Google search index proxy for "Stock Market" | $0.0 \le s \le 100.0$ |
| `Inflation` | `float` | Google search index proxy for "Inflation" | $0.0 \le s \le 100.0$ |
| `Recession` | `float` | Google search index proxy for "Recession" | $0.0 \le s \le 100.0$ |
| `Interest_Rates`| `float` | Google search index proxy for "Interest Rates" | $0.0 \le s \le 100.0$ |
| `Target_Volatility`| `float`| Forward 5-day / 10-day market volatility (Target)| $> 0.0$ |

---

## 4. REST API Specification

### Endpoint: `POST /api/predict`
- **Description:** Real-time inference endpoint for algorithmic systems.
- **Headers:** `Content-Type: application/json`

#### Request Payload:
```json
{
  "ticker": "AAPL"
}
```

#### Success Response (`200 OK`):
```json
{
  "status": "success",
  "ticker": "AAPL",
  "predicted_volatility": 0.1842,
  "annualized_pct": 18.42,
  "risk_tier": "Moderate",
  "risk_label": "Moderate Volatility — Normal Market Conditions",
  "garch_baseline_volatility": 0.1795,
  "garch_baseline_pct": 17.95,
  "latency_ms": 1.84,
  "total_latency_ms": 342.15,
  "meta": {
    "name": "Apple Inc.",
    "currency": "USD",
    "last_price": 234.50,
    "change_pct": 1.15,
    "data_points": 21,
    "fetched_at": "2026-09-07 18:25:00"
  },
  "features_used": {
    "Open": 232.10,
    "High": 235.00,
    "Low": 231.80,
    "Close": 234.50,
    "Volume": 48210300,
    "Returns": 0.0103,
    "Volatility": 0.1812,
    "Stock_Market": 50.0,
    "Inflation": 45.0,
    "Recession": 30.0,
    "Interest_Rates": 40.0
  }
}
```

#### Error Response (`400 Bad Request`):
```json
{
  "status": "error",
  "message": "Missing 'ticker' in JSON request body."
}
```

#### Error Response (`404 Not Found / 422 Unprocessable`):
```json
{
  "status": "error",
  "message": "No data returned for ticker 'INVALID_TICKER'. Verify the symbol."
}
```

---

## 5. Logging and Exception Handling

### 5.1 Custom Exception (`src.volatility_prediction.exception`)
Captures detailed file name, line number, and error message from `sys.exc_info()`:
```python
def error_message_detail(error, error_detail: sys):
    _, _, exc_tb = error_detail.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename
    return f"Error occurred in python script name [{file_name}] line number [{exc_tb.tb_lineno}] error message [{str(error)}]"
```

### 5.2 Centralized Logger (`src.volatility_prediction.logger`)
- Generates log files in `logs/` formatted as `[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s`.
- Reused across both `src/` core components and `live_prediction/` modules.

---

## 6. Testing Strategy & Test Suites

The test architecture consists of 3 distinct test modules in `tests/`:

1. **`test_app.py`**:
   - `test_index()`: Verifies root route returns HTTP 200 and loads landing page.
   - `test_predict_datapoint()`: Verifies form POST handling.
2. **`test_live_app.py`**:
   - Tests `/` (200 OK).
   - Tests `/live-predict` with GET (302 redirect).
   - Tests `/live-predict` with empty ticker (error handling).
   - Tests `/api/predict` JSON endpoint with valid and invalid payloads.
3. **`test_pipeline.py`**:
   - Tests `LiveFetcher._build_feature_row()` columns, types, and shape.
   - Tests `LiveFetcher._compute_garch()` convergence and graceful degradation on missing package or sparse data.
   - Tests `LivePredictor._classify()` risk boundary conditions (0.12, 0.22, inf).

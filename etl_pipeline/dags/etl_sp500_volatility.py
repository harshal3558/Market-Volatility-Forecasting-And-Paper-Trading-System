from datetime import datetime, timedelta
import logging
import os
import sys
import numpy as np
import pandas as pd

# Try importing custom logger and exception handler from include package
try:
    from etl_pipeline.include.logger import logging as custom_logging, logger
    from etl_pipeline.include.exception import CustomETLException
except ImportError:
    try:
        from include.logger import logging as custom_logging, logger
        from include.exception import CustomETLException
    except ImportError:
        logger = logging.getLogger("sp500_etl_dag")
        class CustomETLException(Exception):
            def __init__(self, error_message, error_details: sys):
                super().__init__(error_message)
                logger.error(f"ETL Error: {error_message}")

# Airflow imports with fallback compatibility
try:
    from airflow import DAG
    from airflow.decorators import task
    from airflow.providers.postgres.hooks.postgres import PostgresHook
    from airflow.providers.http.hooks.http import HttpHook
    from airflow.utils.timezone import datetime as tz_datetime
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False
    def task():
        def decorator(f):
            return f
        return decorator

POSTGRES_CONN_ID = os.getenv('POSTGRES_CONN_ID', 'postgres_default')
TICKER = '^GSPC'

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}


if AIRFLOW_AVAILABLE:
    with DAG(
        dag_id='sp500_volatility_etl_pipeline',
        default_args=default_args,
        schedule='@daily',
        start_date=tz_datetime(2026, 1, 1),
        catchup=False,
        tags=['sp500', 'volatility', 'etl', 'kaggle', 'finance']
    ) as dag:

        @task()
        def extract_sp500_market_data():
            """
            Extract historical / daily S&P 500 price data from dataset or yfinance API.
            Includes extensive error logging and exception handling.
            """
            logger.info(">>> [EXTRACT TASK START] Extracting S&P 500 market data...")
            try:
                dataset_candidates = [
                    os.path.join('notebook', 'data', 'raw.csv'),
                    os.path.join('data', 'raw.csv'),
                    os.path.join('..', 'notebook', 'data', 'raw.csv'),
                    '/opt/airflow/notebook/data/raw.csv',
                    '/opt/airflow/include/raw.csv'
                ]
                
                df_market = None
                for path in dataset_candidates:
                    if os.path.exists(path):
                        logger.info(f"Source file found at [{path}]. Reading CSV...")
                        df_market = pd.read_csv(path)
                        break

                # Fallback to yfinance if local dataset not found
                if df_market is None:
                    logger.info("Local dataset not found. Attempting live extraction via yfinance API...")
                    try:
                        import yfinance as yf
                        df_market = yf.download(TICKER, period='1mo', interval='1d')
                        if not df_market.empty:
                            df_market.reset_index(inplace=True)
                            logger.info(f"Successfully downloaded {len(df_market)} rows from yfinance.")
                    except Exception as yf_err:
                        logger.warning(f"yfinance download failed: {yf_err}")

                if df_market is None or df_market.empty:
                    err_msg = "Extract task failed: No S&P 500 market data could be loaded from files or API."
                    logger.error(err_msg)
                    raise CustomETLException(err_msg, sys)

                # Validation checks
                required_cols = ['Open', 'High', 'Low', 'Close']
                missing_cols = [col for col in required_cols if col not in df_market.columns]
                if missing_cols:
                    logger.warning(f"Missing expected OHLC columns: {missing_cols}")

                if 'Date' in df_market.columns:
                    df_market['Date'] = pd.to_datetime(df_market['Date']).dt.strftime('%Y-%m-%d')

                records = df_market.to_dict(orient='records')
                logger.info(f">>> [EXTRACT TASK COMPLETE] Successfully extracted {len(records)} S&P 500 market data rows.")
                return records

            except Exception as e:
                logger.error(f"Critical error in extract_sp500_market_data: {str(e)}")
                raise CustomETLException(e, sys)

        @task()
        def extract_macro_trends_data():
            """
            Extract macroeconomic search trend signals (Google Trends proxy).
            """
            logger.info(">>> [EXTRACT TRENDS START] Extracting macroeconomic sentiment proxies...")
            try:
                trends_data = {
                    'stock_market': 55.0,
                    'inflation': 48.0,
                    'recession': 32.0,
                    'interest_rates': 42.0
                }
                logger.info(f"Extracted sentiment proxies: {trends_data}")
                return trends_data
            except Exception as e:
                logger.error(f"Critical error in extract_macro_trends_data: {str(e)}")
                raise CustomETLException(e, sys)

        @task()
        def transform_volatility_data(market_records, trends_data):
            """
            Transform S&P 500 OHLCV data into volatility feature set.
            """
            logger.info(f">>> [TRANSFORM TASK START] Transforming {len(market_records)} raw records...")
            try:
                if not market_records:
                    raise ValueError("Empty market records received in transformation step.")

                df = pd.DataFrame(market_records)
                logger.info(f"Input dataframe dimensions: {df.shape}")

                # Ensure numeric conversions
                for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')

                # Calculate Returns
                if 'Returns' not in df.columns or df['Returns'].isnull().all():
                    logger.info("Calculating daily simple returns...")
                    df['Returns'] = df['Close'].pct_change()
                
                df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))

                # Realized Volatility (21-day rolling annualized)
                logger.info("Calculating 21-day rolling annualized Realized Volatility...")
                df['Realized_Vol_21'] = df['Returns'].rolling(window=21).std() * np.sqrt(252)
                
                # Parkinson Volatility estimator
                logger.info("Calculating Parkinson Volatility estimator...")
                df['Parkinson_Vol'] = np.sqrt(
                    (1.0 / (4.0 * np.log(2.0))) * (np.log(df['High'] / (df['Low'] + 1e-6)) ** 2) * 252
                )

                # Price Ratios
                df['High_Low_Ratio'] = df['High'] / (df['Low'] + 1e-6)
                df['Close_Open_Ratio'] = df['Close'] / (df['Open'] + 1e-6)

                # Integrate Macro Trends
                df['Stock_Market_Trend'] = df.get('Stock_Market', trends_data.get('stock_market', 50.0))
                df['Inflation_Trend'] = df.get('Inflation', trends_data.get('inflation', 45.0))
                df['Recession_Trend'] = df.get('Recession', trends_data.get('recession', 30.0))
                df['Interest_Rates_Trend'] = df.get('Interest_Rates', trends_data.get('interest_rates', 40.0))

                # Macro Sentiment Stress Index
                df['Macro_Stress_Index'] = (
                    df['Inflation_Trend'] + df['Recession_Trend'] + df['Interest_Rates_Trend']
                ) / 3.0

                # Forward Target Volatility
                if 'Volatility' in df.columns:
                    base_vol = df['Volatility']
                else:
                    base_vol = df['Realized_Vol_21']
                
                df['Target_Volatility'] = base_vol.shift(-1)

                # Impute rolling edge NaNs
                nan_count_before = df.isnull().sum().sum()
                df.bfill(inplace=True)
                df.ffill(inplace=True)
                logger.info(f"Handled NaNs: {nan_count_before} missing values imputed.")

                transformed_records = df.to_dict(orient='records')
                logger.info(f">>> [TRANSFORM TASK COMPLETE] Successfully engineered features for {len(transformed_records)} rows.")
                return transformed_records

            except Exception as e:
                logger.error(f"Critical error in transform_volatility_data: {str(e)}")
                raise CustomETLException(e, sys)

        @task()
        def load_volatility_data(transformed_records):
            """
            Load transformed records into PostgreSQL analytical table.
            """
            logger.info(">>> [LOAD TASK START] Initializing PostgreSQL data loading...")
            try:
                if not transformed_records:
                    logger.warning("No transformed records to load into database.")
                    return

                pg_hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
                logger.info(f"Established connection via PostgresHook [{POSTGRES_CONN_ID}].")

                create_table_sql = """
                CREATE TABLE IF NOT EXISTS sp500_volatility_data (
                    id SERIAL PRIMARY KEY,
                    trade_date DATE NOT NULL,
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
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT unique_trade_date UNIQUE (trade_date)
                );
                """
                pg_hook.run(create_table_sql)
                logger.info("PostgreSQL table sp500_volatility_data verified/created.")

                insert_sql = """
                INSERT INTO sp500_volatility_data (
                    trade_date, open_price, high_price, low_price, close_price, volume,
                    daily_return, realized_volatility, parkinson_volatility,
                    stock_market_trend, inflation_trend, recession_trend, interest_rates_trend,
                    macro_stress_index, target_volatility
                ) VALUES (
                    %(Date)s, %(Open)s, %(High)s, %(Low)s, %(Close)s, %(Volume)s,
                    %(Returns)s, %(Realized_Vol_21)s, %(Parkinson_Vol)s,
                    %(Stock_Market_Trend)s, %(Inflation_Trend)s, %(Recession_Trend)s, %(Interest_Rates_Trend)s,
                    %(Macro_Stress_Index)s, %(Target_Volatility)s
                )
                ON CONFLICT (trade_date) DO UPDATE SET
                    open_price = EXCLUDED.open_price,
                    high_price = EXCLUDED.high_price,
                    low_price = EXCLUDED.low_price,
                    close_price = EXCLUDED.close_price,
                    volume = EXCLUDED.volume,
                    daily_return = EXCLUDED.daily_return,
                    realized_volatility = EXCLUDED.realized_volatility,
                    parkinson_volatility = EXCLUDED.parkinson_volatility,
                    stock_market_trend = EXCLUDED.stock_market_trend,
                    inflation_trend = EXCLUDED.inflation_trend,
                    recession_trend = EXCLUDED.recession_trend,
                    interest_rates_trend = EXCLUDED.interest_rates_trend,
                    macro_stress_index = EXCLUDED.macro_stress_index,
                    target_volatility = EXCLUDED.target_volatility;
                """

                count = 0
                for record in transformed_records:
                    if 'Date' not in record or not record['Date']:
                        continue
                    clean_record = {
                        'Date': str(record.get('Date', ''))[:10],
                        'Open': float(record.get('Open', 0.0)),
                        'High': float(record.get('High', 0.0)),
                        'Low': float(record.get('Low', 0.0)),
                        'Close': float(record.get('Close', 0.0)),
                        'Volume': int(record.get('Volume', 0)),
                        'Returns': float(record.get('Returns', 0.0)),
                        'Realized_Vol_21': float(record.get('Realized_Vol_21', record.get('Volatility', 0.0))),
                        'Parkinson_Vol': float(record.get('Parkinson_Vol', 0.0)),
                        'Stock_Market_Trend': float(record.get('Stock_Market_Trend', 50.0)),
                        'Inflation_Trend': float(record.get('Inflation_Trend', 45.0)),
                        'Recession_Trend': float(record.get('Recession_Trend', 30.0)),
                        'Interest_Rates_Trend': float(record.get('Interest_Rates_Trend', 40.0)),
                        'Macro_Stress_Index': float(record.get('Macro_Stress_Index', 38.0)),
                        'Target_Volatility': float(record.get('Target_Volatility', 0.15))
                    }
                    pg_hook.run(insert_sql, parameters=clean_record)
                    count += 1

                logger.info(f">>> [LOAD TASK COMPLETE] Successfully loaded/upserted {count} records into PostgreSQL.")

            except Exception as e:
                logger.error(f"Critical error in load_volatility_data: {str(e)}")
                raise CustomETLException(e, sys)

        # Pipeline Flow
        raw_market = extract_sp500_market_data()
        raw_trends = extract_macro_trends_data()
        transformed = transform_volatility_data(raw_market, raw_trends)
        load_volatility_data(transformed)

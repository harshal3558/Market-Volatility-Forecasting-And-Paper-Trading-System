"""
Standalone runner for S&P 500 Volatility ETL Pipeline with custom logging & exception handling
"""

import os
import sys
import pandas as pd
import numpy as np

# Ensure etl_pipeline can be imported from root or etl_pipeline directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

try:
    from etl_pipeline.include.logger import logger
    from etl_pipeline.include.exception import CustomETLException
except ImportError:
    from include.logger import logger
    from include.exception import CustomETLException


def run_standalone_etl():
    logger.info("======================================================================")
    logger.info(">>> Starting S&P 500 Volatility ETL Pipeline (Standalone Mode)")
    logger.info("======================================================================")

    try:
        # 1. EXTRACT
        logger.info("Step 1: Extracting S&P 500 & Macro Sentiment Data...")
        raw_candidates = [
            os.path.join(os.path.dirname(__file__), '..', 'notebook', 'data', 'raw.csv'),
            os.path.join('notebook', 'data', 'raw.csv'),
            os.path.join(os.path.dirname(__file__), 'include', 'raw.csv')
        ]

        df = None
        for path in raw_candidates:
            if os.path.exists(path):
                logger.info(f"Loading raw S&P 500 data from: {path}")
                df = pd.read_csv(path)
                break

        if df is None or df.empty:
            raise CustomETLException("Failed to find and load raw dataset file.", sys)

        logger.info(f"Successfully extracted {len(df)} records with columns: {list(df.columns)}")

        # 2. TRANSFORM
        logger.info("Step 2: Transforming data and engineering volatility indicators...")
        
        # Returns
        if 'Returns' not in df.columns:
            logger.info("Calculating daily simple returns...")
            df['Returns'] = df['Close'].pct_change()

        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Realized 21-Day Volatility
        logger.info("Calculating 21-Day rolling annualized Realized Volatility...")
        df['Realized_Vol_21'] = df['Returns'].rolling(window=21).std() * np.sqrt(252)
        
        # Parkinson High-Low Volatility
        logger.info("Calculating Parkinson Volatility metric...")
        df['Parkinson_Vol'] = np.sqrt((1.0 / (4.0 * np.log(2.0))) * (np.log(df['High'] / df['Low']) ** 2) * 252)
        
        # Macro Sentiment Composite Index
        sentiment_cols = ['Stock_Market', 'Inflation', 'Recession', 'Interest_Rates']
        existing_sent = [c for c in sentiment_cols if c in df.columns]
        if existing_sent:
            df['Macro_Stress_Index'] = df[existing_sent].mean(axis=1)

        # Target Volatility (next day)
        df['Target_Volatility'] = df['Volatility'].shift(-1)
        
        # Impute edge values
        df.bfill(inplace=True)
        df.ffill(inplace=True)

        logger.info(f"Transformation complete. Dataframe dimensions: {df.shape}")

        # 3. LOAD (Save processed data locally)
        logger.info("Step 3: Loading transformed dataset into storage...")
        output_dir = os.path.join(os.path.dirname(__file__), 'include')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'transformed_sp500_volatility.csv')
        
        df.to_csv(output_path, index=False)
        logger.info(f"Saved transformed dataset to: {output_path}")
        logger.info("======================================================================")
        logger.info(f">>> ETL Pipeline Completed Successfully! ({df.shape[0]} rows, {df.shape[1]} columns)")
        logger.info("======================================================================")
        print(f"\nETL Pipeline Execution Successful! Transformed {df.shape[0]} rows and {df.shape[1]} columns.")
        return df

    except Exception as e:
        logger.error(f"ETL Execution encountered an error: {str(e)}")
        raise CustomETLException(e, sys)


if __name__ == "__main__":
    run_standalone_etl()

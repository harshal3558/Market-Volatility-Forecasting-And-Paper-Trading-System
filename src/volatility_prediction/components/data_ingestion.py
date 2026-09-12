import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass, field

from src.volatility_prediction.logger import logging
from src.volatility_prediction.exception import CustomException
from src.volatility_prediction.utils import read_sql_data, read_postgresql_data


# ── Resolve project root from this file's location (works from any CWD) ──
# this file lives at: <project_root>/src/volatility_prediction/components/data_ingestion.py
#   components/ -> volatility_prediction/ -> src/ -> <project_root>  (3 levels up)
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
)


@dataclass
class DataIngestionConfig:
    train_data_path: str = field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, 'artifacts', 'train.csv')
    )
    test_data_path: str = field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, 'artifacts', 'test.csv')
    )
    raw_data_path: str = field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, 'artifacts', 'raw.csv')
    )

    # ----- Local CSV source paths (checked in order) -----
    local_sources: tuple = field(
        default_factory=lambda: (
            os.path.join(_PROJECT_ROOT, 'notebook', 'data', 'raw.csv'),
            os.path.join(_PROJECT_ROOT, 'data', 'raw', 'stock_data.csv'),
        )
    )

    # ----- ETL pipeline output path -----
    etl_output_path: str = field(
        default_factory=lambda: os.path.join(
            _PROJECT_ROOT, 'etl_pipeline', 'data', 'transformed',
            'sp500_volatility_transformed.csv'
        )
    )


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    # ------------------------------------------------------------------ #
    #  Private helpers – each returns a DataFrame or None
    # ------------------------------------------------------------------ #
    def _load_from_local_csv(self) -> pd.DataFrame | None:
        """Try every known local CSV path and return the first that exists."""
        for src in self.ingestion_config.local_sources:
            if os.path.exists(src):
                logging.info(f"[LOCAL CSV] Found dataset at: {src}")
                return pd.read_csv(src)
        logging.info("[LOCAL CSV] No local CSV files found.")
        return None

    def _load_from_etl_output(self) -> pd.DataFrame | None:
        """Load the transformed file produced by the ETL pipeline."""
        path = self.ingestion_config.etl_output_path
        if os.path.exists(path):
            logging.info(f"[ETL OUTPUT] Found ETL pipeline output at: {path}")
            return pd.read_csv(path)
        logging.info("[ETL OUTPUT] ETL output file not found.")
        return None

    def _load_from_postgresql(self) -> pd.DataFrame | None:
        """Read from PostgreSQL (ETL pipeline database target)."""
        logging.info("[POSTGRESQL] Attempting PostgreSQL connection…")
        df = read_postgresql_data()
        if df is not None and not df.empty:
            logging.info(f"[POSTGRESQL] Loaded {len(df)} rows from PostgreSQL.")
            return df
        logging.info("[POSTGRESQL] PostgreSQL returned no data or is unavailable.")
        return None

    def _load_from_mysql(self) -> pd.DataFrame | None:
        """Read from MySQL (legacy / alternative DB)."""
        logging.info("[MYSQL] Attempting MySQL connection…")
        df = read_sql_data()
        if df is not None and not df.empty:
            logging.info(f"[MYSQL] Loaded {len(df)} rows from MySQL.")
            return df
        logging.info("[MYSQL] MySQL returned no data or is unavailable.")
        return None

    # ------------------------------------------------------------------ #
    #  Main entry-point
    # ------------------------------------------------------------------ #
    def initiate_data_ingestion(self):
        """
        Cascading data-source strategy
        ───────────────────────────────
        1. Local CSV files  (fastest, zero-dependency)
        2. ETL pipeline output CSV
        3. PostgreSQL database  (ETL pipeline loads data here)
        4. MySQL database       (legacy fallback)

        Raises CustomException if ALL sources fail.
        """
        logging.info("Initiating data ingestion method")
        try:
            df = None

            # --- Priority 1: Local CSV ---
            df = self._load_from_local_csv()

            # --- Priority 2: ETL pipeline output ---
            if df is None:
                df = self._load_from_etl_output()

            # --- Priority 3: PostgreSQL ---
            if df is None:
                df = self._load_from_postgresql()

            # --- Priority 4: MySQL (legacy) ---
            if df is None:
                df = self._load_from_mysql()

            # --- All sources exhausted ---
            if df is None or df.empty:
                raise FileNotFoundError(
                    "All data sources exhausted. Ensure at least one of the "
                    "following is available:\n"
                    f"  • Local CSVs: {self.ingestion_config.local_sources}\n"
                    f"  • ETL output: {self.ingestion_config.etl_output_path}\n"
                    "  • PostgreSQL database (POSTGRES_* env vars)\n"
                    "  • MySQL database (host/user/password/db env vars)"
                )

            logging.info(f"Dataset loaded successfully — shape: {df.shape}")

            # ---- Persist raw data ----
            os.makedirs(
                os.path.dirname(self.ingestion_config.train_data_path),
                exist_ok=True,
            )
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logging.info(f"Raw data saved to {self.ingestion_config.raw_data_path}")

            # ---- Time-series train / test split (80 / 20, no shuffle) ----
            train_set, test_set = train_test_split(
                df, test_size=0.2, shuffle=False
            )

            train_set.to_csv(
                self.ingestion_config.train_data_path, index=False, header=True
            )
            test_set.to_csv(
                self.ingestion_config.test_data_path, index=False, header=True
            )

            logging.info(
                f"Train/Test split complete — "
                f"Train: {train_set.shape}, Test: {test_set.shape}"
            )
            logging.info("Data Ingestion has completed successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()
    print(f"Train data path: {train_data}")
    print(f"Test data path:  {test_data}")


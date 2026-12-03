import os
import sys
import pickle
import dill
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from src.volatility_prediction.exception import CustomException
from src.volatility_prediction.logger import logging
from dotenv import load_dotenv

load_dotenv()

# MySQL connection env vars
host = os.getenv("host")
user = os.getenv("user")
password = os.getenv("password")
db = os.getenv('db')

# PostgreSQL connection env vars
pg_host = os.getenv("POSTGRES_HOST", "localhost")
pg_port = os.getenv("POSTGRES_PORT", "5432")
pg_user = os.getenv("POSTGRES_USER", "airflow")
pg_password = os.getenv("POSTGRES_PASSWORD", "airflow")
pg_db = os.getenv("POSTGRES_DB", "airflow")


def read_sql_data(query="SELECT * FROM market_volatility"):
    """
    Reads data from MySQL database if configured
    """
    logging.info("Reading MySQL database started")
    try:
        import pymysql
        mydb = pymysql.connect(
            host=host,
            user=user,
            password=password,
            db=db
        )
        logging.info(f"MySQL Connection Established: {mydb}")
        df = pd.read_sql_query(query, mydb)
        return df
    except Exception as ex:
        logging.warning(f"Could not connect to MySQL database: {ex}")
        return None


def read_postgresql_data(query="SELECT * FROM sp500_volatility_data"):
    """
    Reads data from PostgreSQL database (ETL pipeline target) if configured
    """
    logging.info("Reading PostgreSQL database started")
    try:
        import psycopg2
        conn = psycopg2.connect(
            host=pg_host,
            port=pg_port,
            user=pg_user,
            password=pg_password,
            dbname=pg_db
        )
        logging.info(f"PostgreSQL Connection Established: {pg_host}:{pg_port}/{pg_db}")
        df = pd.read_sql_query(query, conn)
        conn.close()
        logging.info(f"Successfully read {len(df)} rows from PostgreSQL")
        return df
    except Exception as ex:
        logging.warning(f"Could not connect to PostgreSQL database: {ex}")
        return None


def save_object(file_path, obj):
    """
    Saves a python object using pickle
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
        logging.info(f"Object successfully saved at {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """
    Loads a python object using dill/pickle
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models, param):
    """
    Performs grid search CV and evaluates regression models
    """
    try:
        report = {}
        for i in range(len(list(models))):
            model_name = list(models.keys())[i]
            model = list(models.values())[i]
            para = param.get(model_name, {})

            logging.info(f"Training model: {model_name}")
            
            if para:
                tscv = TimeSeriesSplit(n_splits=3)
                gs = GridSearchCV(model, para, cv=tscv, scoring='r2', n_jobs=-1)
                gs.fit(X_train, y_train)
                model.set_params(**gs.best_params_)
            
            model.fit(X_train, y_train)

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            test_mae = mean_absolute_error(y_test, y_test_pred)
            test_mape = float(np.mean(np.abs((y_test - y_test_pred) / np.maximum(np.abs(y_test), 1e-6))) * 100)
            
            # Directional accuracy (% of correct expansion/contraction trend predictions)
            if len(y_test) > 1:
                actual_dir = np.diff(y_test) > 0
                pred_dir = np.diff(y_test_pred) > 0
                dir_acc = float(np.mean(actual_dir == pred_dir) * 100)
            else:
                dir_acc = 100.0

            report[model_name] = test_model_score
            logging.info(
                f"Model: {model_name} | Test R2: {test_model_score:.4f} | RMSE: {test_rmse:.6f} | "
                f"MAE: {test_mae:.6f} | MAPE: {test_mape:.2f}% | Dir Acc: {dir_acc:.2f}%"
            )

        return report
    except Exception as e:
        raise CustomException(e, sys)

import os
import sys
from dataclasses import dataclass
from urllib.parse import urlparse

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.volatility_prediction.logger import logging
from src.volatility_prediction.exception import CustomException
from src.volatility_prediction.utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join('artifacts', 'model.pkl')


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def eval_metrics(self, actual, pred):
        r2 = r2_score(actual, pred)
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        mape = float(np.mean(np.abs((actual - pred) / np.maximum(np.abs(actual), 1e-6))) * 100)
        if len(actual) > 1:
            actual_dir = np.diff(actual) > 0
            pred_dir = np.diff(pred) > 0
            dir_acc = float(np.mean(actual_dir == pred_dir) * 100)
        else:
            dir_acc = 100.0
        return r2, rmse, mae, mape, dir_acc

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting training and testing input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                'Linear Regression': LinearRegression(),
                'Ridge': Ridge(),
                'ElasticNet': ElasticNet(random_state=42, max_iter=5000),
                'Huber': HuberRegressor(max_iter=1000),
                'Decision Tree': DecisionTreeRegressor(random_state=42),
                'Random Forest': RandomForestRegressor(random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(random_state=42),
            }

            params = {
                'Linear Regression': {},
                'Ridge': {
                    'alpha': [0.1, 1.0, 10.0, 50.0]
                },
                'ElasticNet': {
                    'alpha': [0.0005, 0.001, 0.01, 0.1],
                    'l1_ratio': [0.2, 0.5, 0.8],
                },
                'Huber': {
                    'alpha': [0.0001, 0.001, 0.01, 0.1],
                    'epsilon': [1.25, 1.35, 1.5],
                },
                'Decision Tree': {
                    'max_depth': [3, 5, 8, None],
                    'min_samples_split': [2, 5]
                },
                'Random Forest': {
                    'n_estimators': [50, 100, 150],
                    'max_depth': [4, 8, 12, None]
                },
                'Gradient Boosting': {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'max_depth': [3, 5]
                },
            }

            try:
                from xgboost import XGBRegressor
                models['XGBoost'] = XGBRegressor(random_state=42, verbosity=0)
                params['XGBoost'] = {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.03, 0.1],
                    'max_depth': [3, 5],
                }
            except ImportError:
                pass

            try:
                from lightgbm import LGBMRegressor
                models['LightGBM'] = LGBMRegressor(random_state=42, verbose=-1)
                params['LightGBM'] = {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.03, 0.1],
                    'max_depth': [3, 5],
                }
                models['LightGBM Huber'] = LGBMRegressor(
                    objective='huber', random_state=42, verbose=-1
                )
                params['LightGBM Huber'] = {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.03, 0.1],
                    'max_depth': [3, 5],
                }
            except ImportError:
                pass

            try:
                from catboost import CatBoostRegressor
                models['CatBoost'] = CatBoostRegressor(
                    random_state=42, verbose=0, allow_writing_files=False
                )
                params['CatBoost'] = {
                    'iterations': [100, 200],
                    'learning_rate': [0.03, 0.1],
                    'depth': [4, 6],
                }
            except ImportError:
                pass

            logging.info("Evaluating regression models with GridSearchCV")
            model_report: dict = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params
            )

            # Get best model score and name
            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

            logging.info(f"Best model selected: {best_model_name} with R2 Score: {best_model_score:.4f}")

            # Optional MLflow tracking with graceful fallback
            try:
                import mlflow
                import mlflow.sklearn
                mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "")
                if mlflow_uri:
                    mlflow.set_registry_uri(mlflow_uri)
                    with mlflow.start_run():
                        predicted = best_model.predict(X_test)
                        r2, rmse, mae, mape, dir_acc = self.eval_metrics(y_test, predicted)
                        mlflow.log_params(best_model.get_params())
                        mlflow.log_metric("r2_score", r2)
                        mlflow.log_metric("rmse", rmse)
                        mlflow.log_metric("mae", mae)
                        mlflow.log_metric("mape", mape)
                        mlflow.log_metric("directional_accuracy", dir_acc)
                        mlflow.sklearn.log_model(best_model, "model")
            except Exception as ml_err:
                logging.info(f"MLflow logging skipped/informational: {ml_err}")

            if best_model_score < 0.1:
                logging.warning("Best model score is low (< 0.1 R2), but saving the best available model.")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted = best_model.predict(X_test)
            r2, rmse, mae, mape, dir_acc = self.eval_metrics(y_test, predicted)
            logging.info(
                f"Final Model Evaluation -> R2 Score: {r2:.4f}, RMSE: {rmse:.6f}, "
                f"MAE: {mae:.6f}, MAPE: {mape:.2f}%, Dir Acc: {dir_acc:.2f}%"
            )

            return {
                "best_model_name": best_model_name,
                "r2_score": r2,
                "rmse": rmse,
                "mae": mae,
                "mape": mape,
                "directional_accuracy": dir_acc
            }

        except Exception as e:
            raise CustomException(e, sys)

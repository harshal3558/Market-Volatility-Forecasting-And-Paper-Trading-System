import sys
import io
from src.volatility_prediction.exception import CustomException
from src.volatility_prediction.logger import logging
from src.volatility_prediction.components.data_ingestion import DataIngestion
from src.volatility_prediction.components.data_transformation import DataTransformation
from src.volatility_prediction.components.model_trainer import ModelTrainer

# Fix for UnicodeEncodeError in Windows console
if hasattr(sys.stdout, 'encoding') and sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except Exception:
        pass


class TrainingPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        try:
            logging.info("Starting the Volatility Prediction Training Pipeline")

            # 1. Data Ingestion
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()
            logging.info(f"Data Ingestion completed. Train: {train_data_path}, Test: {test_data_path}")

            # 2. Data Transformation
            data_transformation = DataTransformation()
            train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation(
                train_data_path, test_data_path
            )
            logging.info(f"Data Transformation completed. Preprocessor saved at: {preprocessor_path}")

            # 3. Model Training
            model_trainer = ModelTrainer()
            results = model_trainer.initiate_model_trainer(train_arr, test_arr)
            logging.info(f"Model Training completed. Evaluation Results: {results}")

            print(f"Training Pipeline completed successfully!")
            print(f"Best Model: {results['best_model_name']}")
            print(f"R2 Score: {results['r2_score']:.4f}")
            print(f"RMSE: {results['rmse']:.6f}")
            print(f"MAE: {results['mae']:.6f}")
            print(f"MAPE: {results.get('mape', 0.0):.2f}%")
            print(f"Directional Accuracy: {results.get('directional_accuracy', 0.0):.2f}%")

            return results

        except Exception as e:
            logging.error(f"Error in training pipeline: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()

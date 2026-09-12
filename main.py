from src.volatility_prediction.logger import logging
from src.volatility_prediction.exception import CustomException
from src.volatility_prediction.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.volatility_prediction.components.data_transformation import DataTransformation, DataTransformationConfig
from src.volatility_prediction.components.model_trainer import ModelTrainer, ModelTrainerConfig

import sys
import io

# Fix for UnicodeEncodeError in Windows console when libraries print emojis
if hasattr(sys.stdout, 'encoding') and sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except Exception:
        pass

if __name__ == "__main__":
    logging.info("The execution has started")

    try:
        # Data Ingestion
        data_ingestion = DataIngestion()
        train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()

        # Data Transformation
        data_transformation = DataTransformation()
        train_arr, test_arr, _ = data_transformation.initiate_data_transformation(train_data_path, test_data_path)

        # Model Training
        model_trainer = ModelTrainer()
        results = model_trainer.initiate_model_trainer(train_arr, test_arr)
        print("Training completed successfully. Results:")
        print(results)

    except Exception as e:
        logging.info("Custom Exception")
        raise CustomException(e, sys)

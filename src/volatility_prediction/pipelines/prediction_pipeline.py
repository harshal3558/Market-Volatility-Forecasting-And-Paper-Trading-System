import os
import sys
import pandas as pd
from src.volatility_prediction.exception import CustomException
from src.volatility_prediction.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")

            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)

            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            return preds

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    def __init__(self,
                 Open: float,
                 High: float,
                 Low: float,
                 Close: float,
                 Volume: float,
                 Returns: float,
                 Volatility: float,
                 Stock_Market: float,
                 Inflation: float,
                 Recession: float,
                 Interest_Rates: float):

        self.Open = Open
        self.High = High
        self.Low = Low
        self.Close = Close
        self.Volume = Volume
        self.Returns = Returns
        self.Volatility = Volatility
        self.Stock_Market = Stock_Market
        self.Inflation = Inflation
        self.Recession = Recession
        self.Interest_Rates = Interest_Rates

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "Open": [self.Open],
                "High": [self.High],
                "Low": [self.Low],
                "Close": [self.Close],
                "Volume": [self.Volume],
                "Returns": [self.Returns],
                "Volatility": [self.Volatility],
                "Stock_Market": [self.Stock_Market],
                "Inflation": [self.Inflation],
                "Recession": [self.Recession],
                "Interest_Rates": [self.Interest_Rates]
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)

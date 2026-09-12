import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

from src.volatility_prediction.exception import CustomException
from src.volatility_prediction.logger import logging
from src.volatility_prediction.utils import save_object


class FeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.columns_to_cap = [
            'Returns', 'Volatility', 'High_Low_Ratio', 'Sentiment_Index'
        ]
        self.cap_values = {}

    def fit(self, X, y=None):
        try:
            df = pd.DataFrame(X).copy()
            df = self._add_features(df)
            for col in self.columns_to_cap:
                if col in df.columns:
                    q1 = df[col].quantile(0.25)
                    q3 = df[col].quantile(0.75)
                    iqr = q3 - q1
                    self.cap_values[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            return self
        except Exception as e:
            raise CustomException(e, sys)

    def _add_features(self, df):
        df = df.copy()

        # Drop non-feature columns like Date if present
        date_cols = [c for c in df.columns if 'date' in str(c).lower()]
        if date_cols:
            df.drop(columns=date_cols, inplace=True)

        # Ensure numeric types
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Price range ratios
        if 'High' in df.columns and 'Low' in df.columns:
            df['High_Low_Ratio'] = df['High'] / (df['Low'] + 1e-5)

        if 'Close' in df.columns and 'Open' in df.columns:
            df['Close_Open_Ratio'] = df['Close'] / (df['Open'] + 1e-5)

        # Lags for returns and volatility
        if 'Returns' in df.columns:
            df['Returns_Lag1'] = df['Returns'].shift(1).fillna(0)
            df['Returns_Lag2'] = df['Returns'].shift(2).fillna(0)

        if 'Volatility' in df.columns:
            df['Volatility_Lag1'] = df['Volatility'].shift(1).bfill().fillna(0)
            df['Volatility_Lag2'] = df['Volatility'].shift(2).bfill().fillna(0)

        # Sentiment Trends Composite
        sentiment_cols = ['Stock_Market', 'Inflation', 'Recession', 'Interest_Rates']
        existing_sentiments = [c for c in sentiment_cols if c in df.columns]
        if existing_sentiments:
            df['Sentiment_Index'] = df[existing_sentiments].mean(axis=1)
            for col in existing_sentiments:
                df[f'{col}_Lag1'] = df[col].shift(1).fillna(df[col].iloc[0] if len(df) > 0 else 0)

        return df

    def transform(self, X):
        try:
            df = pd.DataFrame(X).copy()
            df = self._add_features(df)

            # Apply Clipping
            for col, (lower, upper) in self.cap_values.items():
                if col in df.columns:
                    df[col] = df[col].clip(lower=lower, upper=upper)

            return df
        except Exception as e:
            raise CustomException(e, sys)


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', 'preprocessor.pkl')


class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformation_object(self):
        try:
            preprocessing_pipeline = Pipeline(steps=[
                ('feature_eng', FeatureEngineering()),
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])

            return preprocessing_pipeline
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Loaded train and test datasets for data transformation")

            target_column_name = 'Target_Volatility'
            if target_column_name not in train_df.columns:
                target_column_name = train_df.columns[-1]

            logging.info(f"Target column identified: {target_column_name}")

            # Drop Date column from features if present
            drop_cols = [target_column_name]
            if 'Date' in train_df.columns:
                drop_cols.append('Date')

            input_feature_train_df = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])
            target_feature_test_df = test_df[target_column_name]

            preprocessing_obj = self.get_data_transformation_object()

            logging.info("Fitting and applying transformation pipeline on dataframes")

            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info("Saving preprocessing pipeline object to artifacts")

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)

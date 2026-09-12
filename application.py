from flask import Flask, request, render_template
import pandas as pd
import numpy as np
import os
import sys

from src.volatility_prediction.pipelines.prediction_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    else:
        try:
            data = CustomData(
                Open=float(request.form.get('Open', 4500.0)),
                High=float(request.form.get('High', 4550.0)),
                Low=float(request.form.get('Low', 4480.0)),
                Close=float(request.form.get('Close', 4520.0)),
                Volume=float(request.form.get('Volume', 35000000)),
                Returns=float(request.form.get('Returns', 0.005)),
                Volatility=float(request.form.get('Volatility', 0.15)),
                Stock_Market=float(request.form.get('Stock_Market', 50.0)),
                Inflation=float(request.form.get('Inflation', 45.0)),
                Recession=float(request.form.get('Recession', 30.0)),
                Interest_Rates=float(request.form.get('Interest_Rates', 40.0))
            )

            pred_df = data.get_data_as_data_frame()
            print("Received prediction input dataframe:\n", pred_df)

            predict_pipeline = PredictPipeline()
            results = predict_pipeline.predict(pred_df)

            predicted_vol = float(results[0])
            annualized_vol_pct = round(predicted_vol * 100, 2)

            # Volatility classification
            if predicted_vol < 0.12:
                risk_level = "Low Volatility (Stable Market)"
                badge_class = "risk-low"
            elif predicted_vol < 0.22:
                risk_level = "Moderate Volatility (Normal Market Fluctuations)"
                badge_class = "risk-moderate"
            else:
                risk_level = "High Volatility (Turbulent / Elevated Risk)"
                badge_class = "risk-high"

            prediction_text = f"Forecasted Volatility: {annualized_vol_pct}% ({risk_level})"

            return render_template(
                'home.html',
                results=prediction_text,
                predicted_val=annualized_vol_pct,
                risk_level=risk_level,
                badge_class=badge_class
            )

        except Exception as e:
            print(f"Error during prediction: {e}")
            return render_template('home.html', results=f"Error processing prediction: {str(e)}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

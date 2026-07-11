# House Price Prediction System

This project provides a simple Flask-based web app that predicts house prices from basic property features such as square footage and the number of rooms.

## Features
- Clean web form for entering property details
- Regression-based price prediction
- Simple evaluation metrics such as R² and MSE

## Setup
1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the app:
   ```bash
   python house_price_prediction.py
   ```
3. Open your browser and visit:
   ```text
   http://127.0.0.1:5000/
   ```

## Project Files
- house_price_prediction.py: Flask application and model training logic
- templates/index.html: Web form interface
- static/style.css: Styling for the UI
- dataset/house_prices.csv: Optional dataset file used if available

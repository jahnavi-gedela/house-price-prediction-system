from __future__ import annotations

import os
from typing import Tuple

import pandas as pd
from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

app = Flask(__name__)

DATASET_PATH = os.path.join(os.path.dirname(__file__), "datset", "house_prices.csv")

DEFAULT_DATA = {
    "square_feet": [1500, 1800, 2400, 3000, 3500, 2200, 2600, 3100, 4000, 1900],
    "num_rooms": [3, 4, 3, 5, 4, 4, 4, 5, 6, 3],
    "price": [400000, 500000, 600000, 650000, 700000, 550000, 620000, 680000, 780000, 480000],
}


def load_dataset() -> pd.DataFrame:
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH)
            if not df.empty and "price" in df.columns.str.lower().tolist():
                return df
        except Exception as exc:
            print(f"Unable to load dataset from {DATASET_PATH}: {exc}")

    return pd.DataFrame(DEFAULT_DATA)


def build_model(df: pd.DataFrame) -> Tuple[LinearRegression, list[str], dict[str, str], dict[str, float], str]:
    target_candidates = [col for col in df.columns if col.lower() in {"price", "saleprice", "target", "house_price"}]
    if not target_candidates:
        raise ValueError("The dataset must contain a price column for training.")

    target_column = target_candidates[0]

    numeric_columns = [
        col for col in df.columns
        if col != target_column and pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 1
    ]

    feature_columns: list[str] = []
    if "square_feet" in numeric_columns:
        feature_columns.append("square_feet")
    elif "sqft" in numeric_columns:
        feature_columns.append("sqft")
    elif numeric_columns:
        feature_columns.append(numeric_columns[0])

    if len(numeric_columns) >= 2 and "num_rooms" in numeric_columns:
        feature_columns.append("num_rooms")
    elif len(numeric_columns) >= 2 and feature_columns and numeric_columns[1] != feature_columns[0]:
        feature_columns.append(numeric_columns[1])

    feature_columns = [col for col in feature_columns if col in df.columns]
    if not feature_columns:
        raise ValueError("The dataset does not contain usable numeric feature columns.")

    X = df[feature_columns]
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "mse": round(float(mean_squared_error(y_test, predictions)), 2),
        "r2": round(float(r2_score(y_test, predictions)), 2),
    }

    feature_labels = {col: col.replace("_", " ").title() for col in feature_columns}
    return model, feature_columns, feature_labels, metrics, target_column


MODEL, FEATURE_COLUMNS, FEATURE_LABELS, MODEL_METRICS, TARGET_COLUMN = build_model(load_dataset())


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            values = []
            for column in FEATURE_COLUMNS:
                raw_value = request.form.get(column, "")
                if raw_value == "":
                    raise ValueError(f"Please enter a value for {FEATURE_LABELS[column]}.")
                values.append(float(raw_value))

            prediction = float(MODEL.predict([values])[0])
            prediction = round(prediction, 2)
        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        prediction=prediction,
        feature_columns=FEATURE_COLUMNS,
        feature_labels=FEATURE_LABELS,
        metrics=MODEL_METRICS,
        target_column=TARGET_COLUMN,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, FOOD_SERIES, EXOGENOUS_SERIES
from src.features import FEATURE_COLUMNS, TARGET_COLUMN, build_training_dataset


def time_split(df: pd.DataFrame, test_months: int = 18):
    cutoff = df["date"].max() - pd.DateOffset(months=test_months)
    train_df = df[df["date"] <= cutoff]
    test_df = df[df["date"] > cutoff]
    return train_df, test_df


def evaluate(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def train(horizon: int = 1):
    df = build_training_dataset(horizon=horizon)
    train_df, test_df = time_split(df)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    candidates = {
        "linear_regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "random_forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = evaluate(y_test, preds)
        fitted[name] = model

    best_name = min(results, key=lambda n: results[n]["mae"])
    best_model = fitted[best_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "food_price_pressure_model.joblib"
    joblib.dump(best_model, model_path)

    metadata = {
        "project": "UK Food Price Pressure API",
        "model_name": best_name,
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_months": horizon,
        "target": TARGET_COLUMN,
        "features": FEATURE_COLUMNS,
        "performance": results,
        "best_model_metrics": results[best_name],
        "dataset": {
            "source": "Office for National Statistics Consumer price inflation time series MM23",
            "food_series": FOOD_SERIES,
            "exogenous_series": EXOGENOUS_SERIES,
            "latest_training_date": str(df["date"].max().date()),
            "rows": int(len(df)),
        },
        "limitations": [
            "National CPI category data is not a household-level forecast.",
            "Predictions should support planning, not replace official ONS releases.",
            "Regional predictions are not enabled until regional price data is added.",
        ],
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    # Save latest feature row per category for API demo prediction without a database.
    latest = df.sort_values("date").groupby("food_category").tail(1)
    latest.to_csv(MODELS_DIR / "latest_features.csv", index=False)

    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    train(horizon=1)

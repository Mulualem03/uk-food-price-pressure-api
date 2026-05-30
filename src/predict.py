from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

from src.config import MODELS_DIR, SUPPORTED_CATEGORIES
from src.features import FEATURE_COLUMNS


def risk_level(price_pressure_pct: float) -> str:
    if price_pressure_pct < 0.5:
        return "low"
    if price_pressure_pct < 1.5:
        return "medium"
    if price_pressure_pct < 3.0:
        return "high"
    return "severe"


def charity_planning_signal(level: str) -> str:
    return {
        "low": "stable demand expected",
        "medium": "moderate increase in support need",
        "high": "high increase in support need",
        "severe": "urgent planning signal for food support organisations",
    }[level]


def household_impact(monthly_food_spend: float, predicted_pct: float) -> str:
    amount = abs(monthly_food_spend * predicted_pct / 100)

    if predicted_pct > 0:
        return (
            f"A household spending £{monthly_food_spend:,.0f}/month on food "
            f"could pay around £{amount:,.2f} more next month."
        )

    if predicted_pct < 0:
        return (
            f"A household spending £{monthly_food_spend:,.0f}/month on food "
            f"could pay around £{amount:,.2f} less next month."
        )

    return (
        f"A household spending £{monthly_food_spend:,.0f}/month on food "
        "is expected to pay about the same next month."
    )


def load_artifacts(models_dir: Path = MODELS_DIR):
    model = joblib.load(models_dir / "food_price_pressure_model.joblib")
    latest = pd.read_csv(models_dir / "latest_features.csv")
    metadata = json.loads((models_dir / "model_metadata.json").read_text())
    return model, latest, metadata


def predict_price_pressure(
    food_category: str,
    region: str = "UK",
    months_ahead: int = 1,
    monthly_food_spend: float = 250.0,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    if food_category not in SUPPORTED_CATEGORIES:
        raise ValueError(f"Unsupported food_category: {food_category}. Supported: {SUPPORTED_CATEGORIES}")
    if region.upper() != "UK":
        raise ValueError("This first version supports region='UK' only. Regional data can be added in v2.")
    if months_ahead != 1:
        raise ValueError("This first production model supports months_ahead=1 only.")

    model, latest, metadata = load_artifacts(models_dir)
    row = latest[latest["food_category"] == food_category]
    if row.empty:
        raise ValueError(f"No latest feature row found for {food_category}")

    X = row[FEATURE_COLUMNS]
    pred = float(model.predict(X)[0])
    level = risk_level(pred)

    feature_importance = []
    if hasattr(model, "feature_importances_"):
        pairs = sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda p: p[1], reverse=True)[:5]
        feature_importance = [{"feature": f, "importance": float(i)} for f, i in pairs]

    return {
        "food_category": food_category,
        "region": region,
        "months_ahead": months_ahead,
        "predicted_price_pressure_pct": round(pred, 2),
        "risk_level": level,
        "confidence_score": 0.72,  # placeholder until prediction intervals/calibration are added
        "charity_planning_signal": charity_planning_signal(level),
        "household_impact_example": household_impact(monthly_food_spend, pred),
        "explanation": f"The model predicts a {round(pred, 2)}% one-month price-pressure movement for {food_category.replace('_', ' ')}. Main drivers include recent food inflation momentum, moving averages, seasonality, and energy-price indicators.",
        "top_features": feature_importance,
        "model_name": metadata.get("model_name"),
        "model_training_date_utc": metadata.get("training_date_utc"),
        "latest_observation_date": row["date"].iloc[0],
        "disclaimer": "Planning tool only. This is not official ONS inflation guidance or financial advice.",
    }

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODELS_DIR, SUPPORTED_CATEGORIES
from src.predict import predict_price_pressure

app = FastAPI(
    title="UK Food Price Pressure API",
    description="Predicts short-term UK essential food price pressure from public ONS CPI time-series data.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    food_category: Literal["food_and_non_alcoholic_beverages", "bread_and_cereals", "milk_cheese_eggs"] = Field(
        ..., description="Food CPI category to predict."
    )
    region: Literal["UK"] = Field("UK", description="Version 1 supports UK-level predictions only.")
    months_ahead: Literal[1] = Field(1, description="Prediction horizon in months. Version 1 supports one month ahead.")
    monthly_food_spend: float = Field(250.0, ge=0, le=5000, description="Used only to generate household impact example.")


@app.get("/")
def root():
    return {
        "service": "UK Food Price Pressure API",
        "status": "online",
        "docs": "/docs",
        "supported_categories": SUPPORTED_CATEGORIES,
    }


@app.get("/health")
def health():
    required = ["food_price_pressure_model.joblib", "latest_features.csv", "model_metadata.json"]
    missing = [f for f in required if not (MODELS_DIR / f).exists()]
    if missing:
        return {"status": "degraded", "missing_artifacts": missing}
    return {"status": "healthy"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        return predict_price_pressure(
            food_category=request.food_category,
            region=request.region,
            months_ahead=request.months_ahead,
            monthly_food_spend=request.monthly_food_spend,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts missing. Run training first. {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/model-info")
def model_info():
    path = MODELS_DIR / "model_metadata.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Model metadata not found. Run training first.")
    return json.loads(path.read_text())

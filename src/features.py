from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_RAW, DATA_PROCESSED, FOOD_SERIES, EXOGENOUS_SERIES
from src.data_ingestion import read_ons_csv


def build_category_frame(category: str) -> pd.DataFrame:
    meta = FOOD_SERIES[category]
    raw_file = DATA_RAW / f"{category}_{meta['series_id']}.csv"
    food = read_ons_csv(raw_file, "food_index")

    energy_meta = EXOGENOUS_SERIES["energy_index"]
    energy_file = DATA_RAW / f"energy_index_{energy_meta['series_id']}.csv"
    energy = read_ons_csv(energy_file, "energy_index")

    df = food.merge(energy, on="date", how="left")
    df["food_category"] = category
    return df


def add_time_series_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    df = df.sort_values(["food_category", "date"]).copy()
    group = df.groupby("food_category", group_keys=False)

    df["target_price_pressure_pct"] = group["food_index"].shift(-horizon).div(df["food_index"]).sub(1).mul(100)
    df["previous_month_change_pct"] = group["food_index"].pct_change(1).mul(100)
    df["three_month_change_pct"] = group["food_index"].pct_change(3).mul(100)
    df["six_month_change_pct"] = group["food_index"].pct_change(6).mul(100)
    df["food_index_lag_1"] = group["food_index"].shift(1)
    df["food_index_lag_3"] = group["food_index"].shift(3)
    df["food_index_lag_6"] = group["food_index"].shift(6)
    df["food_index_ma_3"] = group["food_index"].transform(lambda s: s.rolling(3).mean())
    df["food_index_ma_6"] = group["food_index"].transform(lambda s: s.rolling(6).mean())
    df["energy_change_pct"] = df["energy_index"].pct_change(1).mul(100)
    df["energy_change_lag_1"] = df["energy_change_pct"].shift(1)
    df["energy_index_ma_3"] = df["energy_index"].rolling(3).mean()
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["year"] = df["date"].dt.year
    return df


def build_training_dataset(horizon: int = 1) -> pd.DataFrame:
    frames = [build_category_frame(category) for category in FOOD_SERIES]
    df = pd.concat(frames, ignore_index=True)
    df = add_time_series_features(df, horizon=horizon)
    df = df.dropna().reset_index(drop=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / f"training_horizon_{horizon}.csv"
    df.to_csv(out, index=False)
    return df


FEATURE_COLUMNS = [
    "food_index",
    "energy_index",
    "previous_month_change_pct",
    "three_month_change_pct",
    "six_month_change_pct",
    "food_index_lag_1",
    "food_index_lag_3",
    "food_index_lag_6",
    "food_index_ma_3",
    "food_index_ma_6",
    "energy_change_pct",
    "energy_change_lag_1",
    "energy_index_ma_3",
    "month",
    "quarter",
    "month_sin",
    "month_cos",
    "year",
]

TARGET_COLUMN = "target_price_pressure_pct"

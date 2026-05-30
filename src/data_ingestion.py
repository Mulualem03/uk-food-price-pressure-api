from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

import pandas as pd
import requests

from src.config import DATA_RAW, FOOD_SERIES, EXOGENOUS_SERIES

MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def download_file(url: str, output_path: Path, timeout: int = 30) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    output_path.write_bytes(response.content)
    return output_path


def download_all_series() -> Dict[str, Path]:
    """Download raw ONS CSVs for all configured food and exogenous CPI series."""
    outputs: Dict[str, Path] = {}
    for name, meta in {**FOOD_SERIES, **EXOGENOUS_SERIES}.items():
        path = DATA_RAW / f"{name}_{meta['series_id']}.csv"
        outputs[name] = download_file(meta["url"], path)
    return outputs


def parse_ons_period(period: str):
    """Parse ONS period values such as '2026 APR'. Return NaT for annual/quarterly rows."""
    period = str(period).strip().upper()
    match = re.match(r"^(\d{4})\s+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)$", period)
    if not match:
        return pd.NaT
    year, mon = match.groups()
    return pd.Timestamp(year=int(year), month=MONTHS[mon], day=1)


def read_ons_csv(path: Path, value_name: str) -> pd.DataFrame:
    """Read an ONS generated CSV and keep monthly time-series values only.

    ONS generator CSVs normally include a table with columns similar to `Title`, `CDID`,
    `Source dataset`, `PreUnit`, `Unit`, `Release date`, `Next release`, `Important notes`,
    then `DATE` and `VALUE`. This function is defensive because ONS formatting can change.
    """
    raw = pd.read_csv(path)
    date_col = None
    value_col = None
    for col in raw.columns:
        if col.strip().lower() in {"date", "period", "time"}:
            date_col = col
        if col.strip().lower() in {"value", "v4_0", "v4_1"}:
            value_col = col
    if date_col is None or value_col is None:
        # fallback: use the last two likely columns
        possible = [c for c in raw.columns if raw[c].notna().sum() > 10]
        date_col = possible[-2]
        value_col = possible[-1]

    df = raw[[date_col, value_col]].copy()
    df.columns = ["period", value_name]
    df["date"] = df["period"].apply(parse_ons_period)
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    df = df.dropna(subset=["date", value_name]).sort_values("date")
    return df[["date", value_name]].drop_duplicates("date")


if __name__ == "__main__":
    files = download_all_series()
    print("Downloaded:")
    for k, v in files.items():
        print(f"- {k}: {v}")

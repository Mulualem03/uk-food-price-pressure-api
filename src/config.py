from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# ONS time series pages and generator CSVs. Source dataset: MM23 Consumer price inflation time series.
# The generator URLs download the full unfiltered ONS series CSV.
ONS_GENERATOR = "https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/{series_id}/mm23"

FOOD_SERIES = {
    "food_and_non_alcoholic_beverages": {
        "series_id": "d7bu",
        "label": "Food and non-alcoholic beverages",
        "url": ONS_GENERATOR.format(series_id="d7bu"),
    },
    "bread_and_cereals": {
        "series_id": "d7d5",
        "label": "Bread and cereals",
        "url": ONS_GENERATOR.format(series_id="d7d5"),
    },
    "milk_cheese_eggs": {
        "series_id": "d7d8",
        "label": "Milk, cheese and eggs",
        "url": ONS_GENERATOR.format(series_id="d7d8"),
    },
}

EXOGENOUS_SERIES = {
    "energy_index": {
        "series_id": "d7ch",
        "label": "Electricity, gas and other fuels",
        "url": ONS_GENERATOR.format(series_id="d7ch"),
    }
}

SUPPORTED_CATEGORIES = list(FOOD_SERIES.keys())

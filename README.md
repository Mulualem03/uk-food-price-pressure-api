# UK Food Price Pressure API

An end-to-end public-good machine learning project that turns UK public inflation data into a live, callable API for short-term food price pressure prediction.

## Problem

Food price increases affect low-income households, food banks, councils, and charities. Official statistics are available, but many organisations need a simple service that converts recent trends into planning signals.

## What this project builds

- Data ingestion from public ONS CPI time-series data
- Feature engineering for food inflation momentum, moving averages, seasonality, and energy-price indicators
- Baseline and production ML model comparison
- Saved model artifacts with metadata
- FastAPI service with Swagger docs
- Streamlit demo UI
- Hugging Face model-versioning script
- Render deployment config
- Docker support
- Tests and GitHub Actions CI

## Data sources

This first version uses UK-level CPI index data from the Office for National Statistics Consumer price inflation time series dataset, also known as MM23.

| Series | ONS ID | Use |
|---|---:|---|
| Food and non-alcoholic beverages CPI index | D7BU | Main overall food category |
| Bread and cereals CPI index | D7D5 | Essential food category |
| Milk, cheese and eggs CPI index | D7D8 | Essential food category |
| Electricity, gas and other fuels CPI index | D7CH | Exogenous cost-pressure feature |

The model predicts one-month-ahead percentage pressure in the selected food CPI index.

## Folder structure

```text
uk-food-price-pressure-api/
├── api/                  # FastAPI service
├── streamlit_app/        # Streamlit UI
├── src/                  # Data, features, training, prediction code
├── scripts/              # Retraining and Hugging Face upload scripts
├── tests/                # Unit/API tests
├── docs/                 # Model card, API docs, project notes
├── data/                 # Raw and processed data, not committed
├── models/               # Model artifacts, not committed
├── .github/workflows/    # CI pipeline
├── Dockerfile
├── Procfile
├── render.yaml
├── requirements.txt
└── README.md
```

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Train the model

```bash
python scripts/retrain.py
```

This will:

1. Download ONS CSVs into `data/raw/`
2. Build a clean modelling dataset in `data/processed/`
3. Train Linear Regression, Random Forest, and Gradient Boosting models
4. Choose the best model by MAE
5. Save artifacts into `models/`

Expected artifacts:

```text
models/food_price_pressure_model.joblib
models/model_metadata.json
models/latest_features.csv
```

## Run the API locally

```bash
uvicorn api.main:app --reload
```

Open:

```text
http://localhost:8000/docs
```

## Example API request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "food_category": "bread_and_cereals",
    "region": "UK",
    "months_ahead": 1,
    "monthly_food_spend": 250
  }'
```

## Example API response

```json
{
  "food_category": "bread_and_cereals",
  "region": "UK",
  "months_ahead": 1,
  "predicted_price_pressure_pct": 1.24,
  "risk_level": "medium",
  "confidence_score": 0.72,
  "charity_planning_signal": "moderate increase in support need",
  "household_impact_example": "A household spending £250/month on food could pay around £3.10 more next month.",
  "explanation": "The model predicts a 1.24% one-month price-pressure movement for bread and cereals...",
  "top_features": [],
  "disclaimer": "Planning tool only. This is not official ONS inflation guidance or financial advice."
}
```

## Run the Streamlit app locally

In one terminal:

```bash
uvicorn api.main:app --reload
```

In another terminal:

```bash
export API_URL=http://localhost:8000
streamlit run streamlit_app/app.py
```

## Deployment on Render

1. Push the repository to GitHub.
2. Create a new Render Web Service.
3. Connect the GitHub repository.
4. Use these settings:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt && python scripts/retrain.py`
   - Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
5. After deployment, open `/docs` to test the API.

The included `render.yaml` can also be used as a Render Blueprint.

## Deployment on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a new Streamlit app.
3. App file: `streamlit_app/app.py`
4. Add environment variable:
   - `API_URL=https://your-render-api-url.onrender.com`

## Hugging Face model versioning

```bash
huggingface-cli login
python scripts/upload_to_hf.py --repo-id your-username/uk-food-price-pressure-api
```

Upload these files:

- `food_price_pressure_model.joblib`
- `model_metadata.json`
- `latest_features.csv`
- `docs/MODEL_CARD.md`

## Evaluation metrics explained

- **MAE**: average prediction error in percentage points. Lower is better.
- **RMSE**: similar to MAE, but punishes large mistakes more strongly.
- **MAPE**: percentage-style error. Use carefully when target values are near zero.

## Public-good outputs

The `/predict` endpoint returns more than a number:

- predicted price-pressure percentage
- risk level: low, medium, high, severe
- charity planning signal
- household cost impact example
- plain-English explanation
- model metadata

## Limitations

- Version 1 uses UK-level CPI category data, not local supermarket shelf prices.
- Regional prediction is not enabled until suitable regional food price data is added.
- The model is a planning aid, not official inflation guidance.
- Food insecurity is driven by income, debt, housing, benefit policy, transport, and other factors not fully captured here.

## Future improvements

- Add scanner grocery data if/when available through suitable open channels
- Add regional food price or affordability data
- Add fuel and wholesale commodity indicators
- Add calibrated prediction intervals
- Add SHAP explanations in the API response
- Add scheduled monthly retraining after ONS releases
- Add model drift monitoring dashboard
- Add auth/rate limits for production use

## LinkedIn summary

I built an end-to-end ML pipeline that predicts UK essential food price pressure from public ONS inflation data and exposes it through a live FastAPI service.

The goal: help charities, councils, and food-support organisations turn inflation data into practical planning signals.

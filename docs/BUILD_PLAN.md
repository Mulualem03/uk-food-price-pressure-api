# Build Plan

## Day 1: Repository and data ingestion

- Create project structure
- Add requirements
- Add ONS series configuration
- Build downloader for ONS CSVs
- Validate that raw files save to `data/raw/`

## Day 2: Cleaning and feature engineering

- Parse ONS monthly periods
- Merge food and energy CPI series
- Create lag features, moving averages, and seasonality
- Save clean training data

## Day 3: Modelling

- Train Linear Regression baseline
- Train Random Forest and Gradient Boosting
- Evaluate with MAE, RMSE, and MAPE
- Save best model and metadata

## Day 4: API

- Build FastAPI app
- Add `/`, `/health`, `/predict`, `/model-info`
- Add Pydantic validation
- Add response explanations and risk levels

## Day 5: UI

- Build Streamlit demo
- Add input controls
- Show predicted pressure, risk, charity signal, and household impact
- Add top feature bar chart

## Day 6: Quality and deployment

- Add pytest tests
- Add Dockerfile
- Add Render config
- Add GitHub Actions CI
- Add Hugging Face model upload script

## Day 7: Polish

- Write README
- Write model card
- Add screenshots
- Deploy API and UI
- Publish LinkedIn post

# Model Card: UK Food Price Pressure Predictor

## Model name

UK Food Price Pressure Predictor v1

## Intended use

This model predicts one-month-ahead price pressure for selected UK food CPI categories. It is designed as a public-good planning tool for charities, food banks, councils, researchers, and portfolio reviewers.

## Not intended for

- Official inflation forecasting
- Financial advice
- Household budgeting decisions without human judgement
- Individual-level welfare eligibility decisions

## Data

The model uses Office for National Statistics Consumer price inflation time series data, dataset MM23.

Included target food categories:

- Food and non-alcoholic beverages CPI index
- Bread and cereals CPI index
- Milk, cheese and eggs CPI index

Included exogenous indicator:

- Electricity, gas and other fuels CPI index

## Target

One-month-ahead percentage change in the selected food CPI index.

## Features

- Current food CPI index
- Energy CPI index
- One-, three-, and six-month food-price momentum
- Lagged food CPI values
- Moving averages
- Energy-price change and moving average
- Month, quarter, year
- Sine/cosine seasonal encoding

## Model candidates

- Linear Regression baseline
- Random Forest Regressor
- Gradient Boosting Regressor

The training script selects the best model using MAE on a time-based holdout split.

## Metrics

Stored in `models/model_metadata.json` after training:

- MAE
- RMSE
- MAPE

## Ethical considerations

Food insecurity is not caused by prices alone. Income, rent, energy bills, disability, debt, transport, care responsibilities, benefit policy, and local service access also matter. The model should support human planning, not automate decisions about individuals.

## Bias and limitations

- UK-level CPI data can hide local variation.
- CPI categories may not match the actual basket of food purchased by low-income households.
- Model output may be less reliable during shocks, policy changes, supply disruptions, or methodological changes.

## Recommended use

Use as one signal alongside official statistics, local knowledge, food bank demand, household support data, and qualitative community evidence.

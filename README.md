# Sales & Demand Forecasting

A sales forecasting project built for the Future Interns Machine Learning Task 1. The goal: predict future daily sales from historical data and explain the results in a way a store owner or founder could actually act on — not just a model with a good accuracy score.

## What's in this repo

- `forecast.ipynb` — the full notebook: data cleaning, feature engineering, model building, evaluation, forecasting, and a business write-up
- `Superstore.csv` — the dataset used ([Superstore Sales Dataset, Kaggle](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final))

## Approach

1. Cleaned and aggregated ~10,000 transaction-level records into a continuous daily sales series (Feb 2014 – Dec 2017)
2. Engineered time-based features (year, month, day of week) and lag features (sales 1, 7, and 30 days ago)
3. Split the data **chronologically** (not randomly) into train/test sets — the only valid way to evaluate a time series model
4. Built two models and compared them honestly on unseen data:
   - Linear Regression (baseline)
   - Prophet (time-series model with trend + seasonality)
5. Evaluated using MAE, RMSE, and SMAPE
6. Retrained the winning model on the full dataset and forecasted 90 days ahead
7. Visualized historical sales and the forecast on one chart, with an uncertainty range

## Results

| Model | MAE | RMSE | SMAPE |
|---|---|---|---|
| Linear Regression (baseline) | $2,239.60 | $2,919.94 | 84.90% |
| Prophet (final model) | $2,022.06 | $2,869.94 | 82.09% |

Prophet outperformed the baseline on every metric. The model reliably captures the overall trend and weekly/yearly seasonality (including a clear November–December holiday spike), but — like any model — it can't predict one-off, single-day spikes caused by individual large orders, since those aren't a repeating pattern.

## Key takeaway for a business

Use the forecast for the *general level and trend*, not for predicting any single day's exact number. It's useful for planning routine inventory and staffing levels, anticipating the holiday surge, and budgeting cash flow with a realistic range rather than one fixed number. Full reasoning and caveats are in the notebook's Business Interpretation section.

## How to run it

```bash
pip install pandas numpy scikit-learn matplotlib prophet
jupyter notebook forecast.ipynb
```

## Tools used

Python, Pandas, NumPy, Scikit-learn, Prophet, Matplotlib

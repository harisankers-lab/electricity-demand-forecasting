# Time Series Forecasting of Electricity Demand Using XGBoost

A machine learning project that uses historical, time-ordered data to predict electricity demand with XGBoost regression.

## Project Goal

Forecast electricity demand one hour ahead using past demand. This matters because power grids must balance supply and demand in real time.

## Dataset

[Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) from Kaggle. This project uses `PJME_hourly.csv` (PJM East region, 2002 to August 2018, demand in MW).

## Approach

- Checked data quality (order, duplicates, missing timestamps and outliers) and explored demand patterns.
- Created calendar, lag and rolling features using past demand values.
- Created a baseline using a past demand value.
- Tuned XGBoost with five-fold time series cross validation (max_depth=10, n_estimators=500, learning_rate=0.05)
- Evaluated the final model on 2017 to August 2018 (unseen data), then analysed the errors.

## Results

| Test set | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| Baseline (previous hour) | 1,032 | 1,322 | 3.36% |
| XGBoost | 249 | 348 | 0.79% |

XGBoost reduces the MAE by about 76%. The most important feature was the previous hour's demand, followed by the hour of the day.

These results apply to one hour ahead forecasting only.

## Limitations and Future Steps

- Adding weather and holiday features.
- Trying day ahead forecasting.

## How to Run

1. Install the libraries: `pip install pandas numpy matplotlib seaborn xgboost scikit-learn`
2. Download `PJME_hourly.csv` from the link above or directly from the repository.
3. Update the file path in the notebook's `read_csv` line accordingly.
4. Run all cells.

## Acknowledgement

Inspired by Rob Mulla's time series forecasting tutorial with XGBoost.

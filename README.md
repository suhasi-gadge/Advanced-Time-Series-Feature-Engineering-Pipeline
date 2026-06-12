# Advanced Time Series Feature Engineering Pipeline

## Objective

This project implements a reusable Python feature engineering pipeline for time series modeling.

The script loads a public time series dataset, cleans and time-indexes the data, and generates lag, rolling window, expanding window, date-time, and change-based features.

## Public Dataset

**Daily Minimum Temperatures in Melbourne, Australia**

```text
https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv
```

## Target Variable

```text
Temp
```

## Feature Engineering Methods

The pipeline generates the following feature families:

1. **Lag features**
   - `Temp_lag_1`
   - `Temp_lag_2`
   - `Temp_lag_3`
   - `Temp_lag_7`
   - `Temp_lag_14`
   - `Temp_lag_30`

2. **Rolling window statistics**
   - Rolling mean
   - Rolling standard deviation
   - Rolling minimum
   - Rolling maximum
   - Rolling range

3. **Expanding window statistics**
   - Expanding mean
   - Expanding standard deviation
   - Expanding minimum
   - Expanding maximum

4. **Date-time features**
   - Day of week
   - Day name
   - Day of month
   - Day of year
   - Week of year
   - Month
   - Month name
   - Quarter
   - Year
   - Weekend flag
   - Month start flag
   - Month end flag

5. **Change-based features**
   - 1-day difference
   - 7-day difference
   - 1-day percentage change
   - 7-day percentage change

## Files

```text
.
├── ts_feature_pipeline.py
├── output/
│   ├── feature_rich_timeseries.csv
│   └── feature_rich_timeseries_sample.csv
├── README.md
├── validation_report.txt
└── requirements.txt
```

## Run Instructions

### Online run using public dataset

```bash
pip install -r requirements.txt
python ts_feature_pipeline.py --output-dir output
```

### Offline sample run

```bash
python ts_feature_pipeline.py --use-sample --output-dir output
```

### Drop rows with engineered nulls

```bash
python ts_feature_pipeline.py --output-dir output --drop-na
```

## Reusable Class

The main reusable component is:

```python
TimeSeriesFeaturePipeline
```

Example:

```python
pipeline = TimeSeriesFeaturePipeline(
    date_column="Date",
    target_column="Temp",
    lag_periods=[1, 2, 3, 7, 14, 30],
    rolling_windows=[3, 7, 14, 30],
    expanding_min_periods=3,
    drop_na=False,
)

feature_df = pipeline.fit_transform(raw_df)
```

## Task Submission Comment

```text
GitHub Repository Link:
<PASTE_YOUR_GITHUB_REPOSITORY_LINK_HERE>

I implemented an advanced time series feature engineering pipeline in Python using pandas and a public daily temperature dataset. The script loads and cleans the data, applies time indexing, and generates lag, rolling, expanding, date-time, and change-based features through a reusable class-based pipeline.

Included files:
- ts_feature_pipeline.py
- output/feature_rich_timeseries.csv
- output/feature_rich_timeseries_sample.csv
- README.md
- validation_report.txt
- requirements.txt
```

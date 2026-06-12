#!/usr/bin/env python3
"""
ts_feature_pipeline.py

Advanced Time Series Feature Engineering Pipeline

This script demonstrates a reusable feature engineering pipeline for time series
modeling. It loads a public daily weather time series dataset, cleans and indexes
the data, and generates lag, rolling, expanding, and date-time features.

Public dataset:
    Daily Minimum Temperatures in Melbourne, Australia
    Source URL:
    https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv

Target variable:
    Temp

Generated feature types:
    1. Lag features
    2. Rolling mean features
    3. Rolling standard deviation features
    4. Rolling min/max features
    5. Expanding mean/std/min/max features
    6. Date-time calendar features
    7. Difference and percent-change features

Usage:
    python ts_feature_pipeline.py
    python ts_feature_pipeline.py --use-sample
    python ts_feature_pipeline.py --output-dir output
"""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd


DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"


SAMPLE_CSV = """Date,Temp
1981-01-01,20.7
1981-01-02,17.9
1981-01-03,18.8
1981-01-04,14.6
1981-01-05,15.8
1981-01-06,15.8
1981-01-07,15.8
1981-01-08,17.4
1981-01-09,21.8
1981-01-10,20.0
1981-01-11,16.2
1981-01-12,13.3
1981-01-13,16.7
1981-01-14,21.5
1981-01-15,25.0
1981-01-16,20.7
1981-01-17,20.6
1981-01-18,24.8
1981-01-19,17.7
1981-01-20,15.5
1981-01-21,18.2
1981-01-22,12.1
1981-01-23,14.4
1981-01-24,16.0
1981-01-25,16.5
1981-01-26,18.7
1981-01-27,19.4
1981-01-28,17.2
1981-01-29,15.5
1981-01-30,15.1
1981-01-31,15.4
1981-02-01,15.3
1981-02-02,18.8
1981-02-03,21.9
1981-02-04,19.9
1981-02-05,16.6
1981-02-06,16.8
1981-02-07,14.6
1981-02-08,17.1
1981-02-09,25.0
"""


def configure_logging() -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


@dataclass
class TimeSeriesFeaturePipeline:
    """
    Reusable pipeline for generating time series features.

    Args:
        date_column: Name of the date/time column in the input DataFrame.
        target_column: Name of the target variable.
        lag_periods: Lag offsets to create.
        rolling_windows: Rolling window sizes.
        expanding_min_periods: Minimum rows required for expanding statistics.
        drop_na: Whether to drop rows with null values introduced by lag/rolling features.
    """

    date_column: str
    target_column: str
    lag_periods: Iterable[int] = field(default_factory=lambda: [1, 2, 3, 7, 14, 30])
    rolling_windows: Iterable[int] = field(default_factory=lambda: [3, 7, 14, 30])
    expanding_min_periods: int = 3
    drop_na: bool = False

    def fit(self, df: pd.DataFrame) -> "TimeSeriesFeaturePipeline":
        """
        Fit hook for sklearn-style compatibility.

        This feature pipeline is deterministic and does not need fitted parameters.
        """
        self._validate_input_columns(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform raw time series data into a feature-rich DataFrame.

        Returns:
            pandas DataFrame indexed by date with engineered features.
        """
        self._validate_input_columns(df)

        ts_df = self._clean_and_index(df)
        ts_df = self._add_datetime_features(ts_df)
        ts_df = self._add_lag_features(ts_df)
        ts_df = self._add_rolling_features(ts_df)
        ts_df = self._add_expanding_features(ts_df)
        ts_df = self._add_change_features(ts_df)

        if self.drop_na:
            before = len(ts_df)
            ts_df = ts_df.dropna()
            logging.info("Dropped %s rows containing engineered null values.", before - len(ts_df))

        return ts_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform the input DataFrame."""
        return self.fit(df).transform(df)

    def _validate_input_columns(self, df: pd.DataFrame) -> None:
        """Validate required columns."""
        missing = [col for col in [self.date_column, self.target_column] if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

    def _clean_and_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw data, parse the date column, convert target to numeric,
        sort chronologically, and set the datetime index.
        """
        ts_df = df.copy()

        ts_df[self.date_column] = pd.to_datetime(ts_df[self.date_column], errors="coerce")
        ts_df[self.target_column] = pd.to_numeric(ts_df[self.target_column], errors="coerce")

        invalid_date_count = int(ts_df[self.date_column].isna().sum())
        invalid_target_count = int(ts_df[self.target_column].isna().sum())

        if invalid_date_count:
            logging.warning("Dropping %s rows with invalid dates.", invalid_date_count)
        if invalid_target_count:
            logging.warning("Dropping %s rows with invalid target values.", invalid_target_count)

        ts_df = ts_df.dropna(subset=[self.date_column, self.target_column])
        ts_df = ts_df.sort_values(self.date_column)
        ts_df = ts_df.drop_duplicates(subset=[self.date_column], keep="last")
        ts_df = ts_df.set_index(self.date_column)

        # Enforce daily frequency where possible. Missing days remain as gaps if any.
        ts_df = ts_df.asfreq("D")
        ts_df[self.target_column] = ts_df[self.target_column].interpolate(method="time")

        logging.info(
            "Cleaned and indexed time series. rows=%s start=%s end=%s",
            len(ts_df),
            ts_df.index.min().date(),
            ts_df.index.max().date(),
        )

        return ts_df

    def _add_datetime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add calendar/date-time features from the datetime index."""
        out = df.copy()
        iso_calendar = out.index.isocalendar()

        out["day_of_week"] = out.index.dayofweek
        out["day_name"] = out.index.day_name()
        out["day_of_month"] = out.index.day
        out["day_of_year"] = out.index.dayofyear
        out["week_of_year"] = iso_calendar.week.astype(int)
        out["month"] = out.index.month
        out["month_name"] = out.index.month_name()
        out["quarter"] = out.index.quarter
        out["year"] = out.index.year
        out["is_weekend"] = out.index.dayofweek.isin([5, 6]).astype(int)
        out["is_month_start"] = out.index.is_month_start.astype(int)
        out["is_month_end"] = out.index.is_month_end.astype(int)

        return out

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lag features for the target variable."""
        out = df.copy()
        for lag in self.lag_periods:
            out[f"{self.target_column}_lag_{lag}"] = out[self.target_column].shift(lag)
        return out

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling mean, std, min, and max features."""
        out = df.copy()
        target = out[self.target_column]

        for window in self.rolling_windows:
            shifted_target = target.shift(1)
            rolling = shifted_target.rolling(window=window, min_periods=max(2, window // 2))

            out[f"{self.target_column}_rolling_mean_{window}"] = rolling.mean()
            out[f"{self.target_column}_rolling_std_{window}"] = rolling.std()
            out[f"{self.target_column}_rolling_min_{window}"] = rolling.min()
            out[f"{self.target_column}_rolling_max_{window}"] = rolling.max()
            out[f"{self.target_column}_rolling_range_{window}"] = (
                out[f"{self.target_column}_rolling_max_{window}"]
                - out[f"{self.target_column}_rolling_min_{window}"]
            )

        return out

    def _add_expanding_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add expanding window statistics based only on prior observations."""
        out = df.copy()
        shifted_target = out[self.target_column].shift(1)
        expanding = shifted_target.expanding(min_periods=self.expanding_min_periods)

        out[f"{self.target_column}_expanding_mean"] = expanding.mean()
        out[f"{self.target_column}_expanding_std"] = expanding.std()
        out[f"{self.target_column}_expanding_min"] = expanding.min()
        out[f"{self.target_column}_expanding_max"] = expanding.max()

        return out

    def _add_change_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add difference and percentage-change features."""
        out = df.copy()

        out[f"{self.target_column}_diff_1"] = out[self.target_column].diff(1)
        out[f"{self.target_column}_diff_7"] = out[self.target_column].diff(7)
        out[f"{self.target_column}_pct_change_1"] = out[self.target_column].pct_change(1)
        out[f"{self.target_column}_pct_change_7"] = out[self.target_column].pct_change(7)

        return out


def load_public_dataset(url: str = DATA_URL) -> pd.DataFrame:
    """
    Load the public time series dataset from a URL.

    Raises:
        RuntimeError: If the dataset cannot be downloaded or parsed.
    """
    try:
        logging.info("Loading public dataset from %s", url)
        return pd.read_csv(url)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error while loading dataset: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to load public dataset: {exc}") from exc


def load_sample_dataset() -> pd.DataFrame:
    """Load embedded sample data for offline execution."""
    from io import StringIO

    logging.info("Loading embedded sample dataset.")
    return pd.read_csv(StringIO(SAMPLE_CSV))


def write_outputs(feature_df: pd.DataFrame, output_dir: Path) -> None:
    """Write demonstration outputs to CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    full_output = output_dir / "feature_rich_timeseries.csv"
    sample_output = output_dir / "feature_rich_timeseries_sample.csv"

    feature_df.to_csv(full_output)
    feature_df.head(25).to_csv(sample_output)

    logging.info("Wrote full feature-rich dataset to %s", full_output)
    logging.info("Wrote sample feature-rich dataset to %s", sample_output)


def validate_feature_output(feature_df: pd.DataFrame) -> None:
    """
    Validate that the transformed DataFrame contains the expected feature families.
    """
    required_feature_examples = [
        "day_of_week",
        "month",
        "is_weekend",
        "Temp_lag_1",
        "Temp_lag_7",
        "Temp_rolling_mean_7",
        "Temp_rolling_std_7",
        "Temp_rolling_min_7",
        "Temp_rolling_max_7",
        "Temp_expanding_mean",
        "Temp_diff_1",
        "Temp_pct_change_1",
    ]

    missing = [col for col in required_feature_examples if col not in feature_df.columns]
    if missing:
        raise RuntimeError(f"Feature validation failed. Missing columns: {missing}")

    logging.info("Feature validation passed. Generated %s columns.", len(feature_df.columns))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate lag, rolling, expanding, date-time, and change features for a time series dataset."
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Use embedded sample data instead of downloading the public dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Output directory for generated CSV files.",
    )
    parser.add_argument(
        "--drop-na",
        action="store_true",
        help="Drop rows with null values introduced by lag/rolling features.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the demonstration pipeline."""
    configure_logging()
    args = parse_args()

    try:
        raw_df = load_sample_dataset() if args.use_sample else load_public_dataset()

        pipeline = TimeSeriesFeaturePipeline(
            date_column="Date",
            target_column="Temp",
            lag_periods=[1, 2, 3, 7, 14, 30],
            rolling_windows=[3, 7, 14, 30],
            expanding_min_periods=3,
            drop_na=args.drop_na,
        )

        feature_df = pipeline.fit_transform(raw_df)
        validate_feature_output(feature_df)
        write_outputs(feature_df, Path(args.output_dir))

        print("\nFeature-rich DataFrame preview:")
        print(feature_df.head(10).to_string())

        print("\nGenerated columns:")
        for column in feature_df.columns:
            print(f"- {column}")

        logging.info("Time series feature engineering pipeline completed successfully.")
        return 0

    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

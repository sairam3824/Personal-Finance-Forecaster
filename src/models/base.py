from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ForecastBand:
    yhat: float
    yhat_lower: float
    yhat_upper: float


def make_future_dates(history: pd.DataFrame, horizon: int) -> pd.DatetimeIndex:
    last_date = pd.to_datetime(history["ds"]).max()
    return pd.date_range(last_date + pd.offsets.MonthEnd(1), periods=horizon, freq="ME")


def residual_sigma(values: pd.Series) -> float:
    sigma = float(values.std(ddof=0)) if len(values) > 1 else float(values.mean() * 0.1)
    return max(sigma, 1.0)


def baseline_forecast(history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    history = history.sort_values("ds").reset_index(drop=True)
    future_dates = make_future_dates(history, horizon)
    last_value = float(history["y"].iloc[-1]) if not history.empty else 0.0
    seasonal = history["y"].tail(min(12, len(history))).to_list() or [last_value]
    sigma = residual_sigma(history["y"]) if not history.empty else 1.0

    rows = []
    for index, date in enumerate(future_dates):
        value = max(float(seasonal[index % len(seasonal)]), 0.0)
        rows.append(
            {
                "ds": date,
                "yhat": value,
                "yhat_lower": max(value - 1.28 * sigma, 0.0),
                "yhat_upper": value + 1.28 * sigma,
            }
        )
    return pd.DataFrame(rows)


def safe_mape(actual: pd.Series, predicted: pd.Series) -> float:
    actual = actual.astype(float)
    predicted = predicted.astype(float)
    denominator = actual.abs().clip(lower=1e-6)
    return float(((actual - predicted).abs() / denominator).mean())


def add_calendar_features(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    features = df.copy()
    features["month"] = features["ds"].dt.month
    features["day_of_week"] = features["ds"].dt.dayofweek
    try:
        import holidays

        holiday_calendar = holidays.country_holidays(country)
        features["holiday_flag"] = features["ds"].dt.date.map(lambda value: int(value in holiday_calendar))
    except Exception:
        features["holiday_flag"] = 0
    return features


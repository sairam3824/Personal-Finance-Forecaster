from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd

from models.base import add_calendar_features, baseline_forecast, make_future_dates, residual_sigma


class LGBMForecaster:
    feature_columns = [
        "month",
        "day_of_week",
        "lag_1",
        "lag_3",
        "lag_12",
        "rolling_3_mean",
        "holiday_flag",
    ]

    def _engine(self):
        try:
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                min_child_samples=3,
                random_state=7,
                verbosity=-1,
            )
        except ModuleNotFoundError:
            return None

    def _feature_frame(self, history: pd.DataFrame) -> pd.DataFrame:
        df = add_calendar_features(history)
        df["lag_1"] = df["y"].shift(1)
        df["lag_3"] = df["y"].shift(3)
        df["lag_12"] = df["y"].shift(12)
        df["rolling_3_mean"] = df["y"].shift(1).rolling(3).mean()
        return df.dropna().reset_index(drop=True)

    def fit_predict(self, history: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
        history = history.sort_values("ds").reset_index(drop=True)
        if len(history) < 13:
            return baseline_forecast(history, horizon)

        train = self._feature_frame(history)
        if train.empty:
            return baseline_forecast(history, horizon)

        model = self._engine()
        if model is None:
            return self._linear_recursive_forecast(history, horizon)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Could not find the number of physical cores.*",
                    category=UserWarning,
                )
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    model.fit(train[self.feature_columns], train["y"])
            residuals = train["y"] - model.predict(train[self.feature_columns])
            sigma = residual_sigma(pd.Series(residuals))

            series = history.copy()
            rows = []
            for date in make_future_dates(history, horizon):
                feature_row = self._next_feature_row(series, date)
                yhat = float(model.predict(feature_row[self.feature_columns])[0])
                yhat = max(yhat, 0.0)
                rows.append(
                    {
                        "ds": date,
                        "yhat": yhat,
                        "yhat_lower": max(yhat - 1.28 * sigma, 0.0),
                        "yhat_upper": yhat + 1.28 * sigma,
                    }
                )
                series = pd.concat(
                    [series, pd.DataFrame([{"ds": date, "y": yhat}])],
                    ignore_index=True,
                )
            return pd.DataFrame(rows)
        except Exception:
            return self._linear_recursive_forecast(history, horizon)

    def _next_feature_row(self, series: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
        working = pd.concat(
            [series[["ds", "y"]], pd.DataFrame([{"ds": date, "y": np.nan}])],
            ignore_index=True,
        )
        features = add_calendar_features(working)
        features["lag_1"] = features["y"].shift(1)
        features["lag_3"] = features["y"].shift(3)
        features["lag_12"] = features["y"].shift(12)
        features["rolling_3_mean"] = features["y"].shift(1).rolling(3).mean()
        return features.tail(1).fillna(0.0)

    def _linear_recursive_forecast(self, history: pd.DataFrame, horizon: int) -> pd.DataFrame:
        train = self._feature_frame(history)
        X = train[self.feature_columns].to_numpy(dtype=float)
        y = train["y"].to_numpy(dtype=float)
        X_augmented = np.c_[np.ones(len(X)), X]
        coefficients, *_ = np.linalg.lstsq(X_augmented, y, rcond=None)
        fitted = X_augmented @ coefficients
        sigma = residual_sigma(pd.Series(y - fitted))

        series = history.copy()
        rows = []
        for date in make_future_dates(history, horizon):
            feature_row = self._next_feature_row(series, date)
            x = np.r_[1.0, feature_row[self.feature_columns].to_numpy(dtype=float).flatten()]
            yhat = max(float(x @ coefficients), 0.0)
            rows.append(
                {
                    "ds": date,
                    "yhat": yhat,
                    "yhat_lower": max(yhat - 1.28 * sigma, 0.0),
                    "yhat_upper": yhat + 1.28 * sigma,
                }
            )
            series = pd.concat([series, pd.DataFrame([{"ds": date, "y": yhat}])], ignore_index=True)
        return pd.DataFrame(rows)

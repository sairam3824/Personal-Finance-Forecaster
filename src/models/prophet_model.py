from __future__ import annotations

import pandas as pd

from models.base import baseline_forecast, residual_sigma


class ProphetForecaster:
    def fit_predict(self, history: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
        history = history.sort_values("ds").reset_index(drop=True)
        try:
            from prophet import Prophet
        except ModuleNotFoundError:
            return baseline_forecast(history, horizon)

        if len(history) < 6:
            return baseline_forecast(history, horizon)

        try:
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                interval_width=0.8,
            )
            model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
            prophet_df = history[["ds", "y"]].copy()
            model.fit(prophet_df)
            future = model.make_future_dataframe(periods=horizon, freq="ME")
            forecast = model.predict(future).tail(horizon)
            result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
            result["yhat"] = result["yhat"].clip(lower=0.0)
            result["yhat_lower"] = result["yhat_lower"].clip(lower=0.0)
            result["yhat_upper"] = result["yhat_upper"].clip(lower=0.0)

            if result["yhat_upper"].isna().any():
                sigma = residual_sigma(history["y"])
                result["yhat_lower"] = (result["yhat"] - 1.28 * sigma).clip(lower=0.0)
                result["yhat_upper"] = result["yhat"] + 1.28 * sigma
            return result.reset_index(drop=True)
        except Exception:
            return baseline_forecast(history, horizon)

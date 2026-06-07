from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.lgbm_model import LGBMForecaster
from models.prophet_model import ProphetForecaster
from models.tft_model import TFTForecaster


def synthetic_history(length: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2023-01-31", periods=length, freq="ME")
    values = 6000 + 500 * np.sin(np.arange(length) / 3) + np.linspace(0, 900, length)
    return pd.DataFrame({"ds": dates, "y": values})


@pytest.mark.parametrize(
    ("model", "expected_horizon"),
    [
        (ProphetForecaster(), 6),
        (LGBMForecaster(), 6),
        (TFTForecaster(), 6),
    ],
)
def test_each_model_produces_forecast_frame(model, expected_horizon: int) -> None:
    forecast = model.fit_predict(synthetic_history(), horizon=expected_horizon)

    assert list(forecast.columns) == ["ds", "yhat", "yhat_lower", "yhat_upper"]
    assert len(forecast) == expected_horizon
    assert forecast["yhat"].ge(0).all()
    assert forecast["yhat_upper"].ge(forecast["yhat_lower"]).all()


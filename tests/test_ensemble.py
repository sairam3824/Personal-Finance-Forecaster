from __future__ import annotations

import pandas as pd

from pff.ensemble import build_ensemble
from pff.forecasting import build_forecast_ensemble


def test_ensemble_uses_top_two_models_by_inverse_mape() -> None:
    predictions = pd.DataFrame(
        [
            {"category": "Dining", "model": "prophet", "ds": "2025-01-31", "yhat": 100.0, "yhat_lower": 90.0, "yhat_upper": 110.0},
            {"category": "Dining", "model": "lgbm", "ds": "2025-01-31", "yhat": 120.0, "yhat_lower": 100.0, "yhat_upper": 140.0},
            {"category": "Dining", "model": "tft", "ds": "2025-01-31", "yhat": 400.0, "yhat_lower": 300.0, "yhat_upper": 500.0},
        ]
    )
    scores = pd.DataFrame(
        [
            {"category": "Dining", "model": "prophet", "mape": 0.10},
            {"category": "Dining", "model": "lgbm", "mape": 0.20},
            {"category": "Dining", "model": "tft", "mape": 0.90},
        ]
    )

    ensemble = build_ensemble(predictions, scores)
    row = ensemble.iloc[0]

    expected = 100.0 * (10.0 / 15.0) + 120.0 * (5.0 / 15.0)
    assert row["model"] == "ensemble_top2"
    assert abs(row["yhat"] - expected) < 1e-6


def test_dashboard_default_ensemble_falls_back_when_scores_are_empty() -> None:
    predictions = pd.DataFrame(
        [
            {"category": "Dining", "model": "prophet", "ds": "2025-01-31", "yhat": 100.0, "yhat_lower": 80.0, "yhat_upper": 120.0},
            {"category": "Dining", "model": "lgbm", "ds": "2025-01-31", "yhat": 120.0, "yhat_lower": 90.0, "yhat_upper": 150.0},
        ]
    )

    ensemble = build_forecast_ensemble(predictions, pd.DataFrame())

    assert len(ensemble) == 1
    assert ensemble.loc[0, "model"] == "ensemble_mean"
    assert ensemble.loc[0, "yhat"] == 110.0

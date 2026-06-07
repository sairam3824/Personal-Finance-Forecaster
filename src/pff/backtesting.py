from __future__ import annotations

import pandas as pd

from models.base import safe_mape
from pff.modeling import model_registry


def walk_forward_backtest(panel: pd.DataFrame, months: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail_rows = []
    for category, history in panel.groupby("category"):
        history = history.sort_values("ds").reset_index(drop=True)
        if len(history) < 14:
            continue
        start_idx = max(12, len(history) - months)
        for cutoff in range(start_idx, len(history)):
            train = history.iloc[:cutoff].copy()
            actual = history.iloc[cutoff]
            for model_name, model in model_registry().items():
                prediction = model.fit_predict(train, horizon=1).iloc[0]
                detail_rows.append(
                    {
                        "category": category,
                        "model": model_name,
                        "cutoff_month": actual["ds"],
                        "actual": float(actual["y"]),
                        "predicted": float(prediction["yhat"]),
                        "mape": safe_mape(pd.Series([actual["y"]]), pd.Series([prediction["yhat"]])),
                    }
                )
    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        return (
            pd.DataFrame(columns=["category", "model", "mape"]),
            pd.DataFrame(columns=["category", "model", "cutoff_month", "actual", "predicted", "mape"]),
        )
    summary = (
        detail.groupby(["category", "model"], as_index=False)["mape"]
        .mean()
        .sort_values(["category", "mape"])
    )
    return summary, detail.sort_values(["category", "cutoff_month", "model"])

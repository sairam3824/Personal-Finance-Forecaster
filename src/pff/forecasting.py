from __future__ import annotations

from pathlib import Path

import pandas as pd

from pff.backtesting import walk_forward_backtest
from pff.datasets import load_transaction_frame, monthly_category_spend
from pff.ensemble import build_ensemble
from pff.modeling import model_registry


def forecast_all_categories(panel: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
    predictions = []
    for category, history in panel.groupby("category"):
        history = history.sort_values("ds").reset_index(drop=True)
        if history["y"].sum() == 0:
            continue
        for name, model in model_registry().items():
            result = model.fit_predict(history, horizon=horizon)
            result["category"] = category
            result["model"] = name
            predictions.append(result)
    if not predictions:
        return pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper", "category", "model"])
    return pd.concat(predictions, ignore_index=True)


def build_forecast_ensemble(predictions: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return predictions.copy()

    if scores.empty:
        ensemble = pd.DataFrame(columns=["category", "ds", "yhat", "yhat_lower", "yhat_upper", "model"])
    else:
        ensemble = build_ensemble(predictions, scores)

    ensemble_categories = set(ensemble["category"]) if "category" in ensemble else set()
    missing_categories = sorted(set(predictions["category"]) - ensemble_categories)
    if missing_categories:
        fallback = (
            predictions.loc[predictions["category"].isin(missing_categories)]
            .groupby(["category", "ds"], as_index=False)[["yhat", "yhat_lower", "yhat_upper"]]
            .mean()
            .sort_values(["category", "ds"])
        )
        fallback["model"] = "ensemble_mean"
        ensemble = pd.concat([ensemble, fallback], ignore_index=True)
    return ensemble.sort_values(["category", "ds"]).reset_index(drop=True)


def forecast_with_ensemble(panel: pd.DataFrame, horizon: int = 6, backtest_months: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = forecast_all_categories(panel, horizon=horizon)
    summary, _ = walk_forward_backtest(panel, months=backtest_months)
    if predictions.empty:
        return predictions, summary
    ensemble = build_forecast_ensemble(predictions, summary)
    combined = pd.concat([predictions, ensemble], ignore_index=True).sort_values(["category", "model", "ds"])
    return combined.reset_index(drop=True), summary


def forecast_from_db(db_path: str | Path | None = None, horizon: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    transactions = load_transaction_frame(db_path)
    panel = monthly_category_spend(transactions)
    predictions, _ = forecast_with_ensemble(panel, horizon=horizon)
    return transactions, predictions


def save_forecast_csv(predictions: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    return output_path


def apply_what_if_adjustments(
    forecast_df: pd.DataFrame,
    adjustments: dict[str, float],
) -> pd.DataFrame:
    adjusted = forecast_df.copy()
    for category, pct in adjustments.items():
        mask = adjusted["category"] == category
        factor = 1.0 + pct
        adjusted.loc[mask, ["yhat", "yhat_lower", "yhat_upper"]] = (
            adjusted.loc[mask, ["yhat", "yhat_lower", "yhat_upper"]] * factor
        )
    return adjusted


def blend_with_scores(
    predictions: pd.DataFrame,
    backtest_scores: pd.DataFrame,
) -> pd.DataFrame:
    return build_ensemble(predictions, backtest_scores)

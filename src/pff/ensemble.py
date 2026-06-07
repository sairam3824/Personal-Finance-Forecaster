from __future__ import annotations

import pandas as pd


def inverse_mape_weights(scores: pd.DataFrame) -> pd.DataFrame:
    top_two = (
        scores.sort_values(["category", "mape"])
        .groupby("category", as_index=False)
        .head(2)
        .copy()
    )
    top_two["weight"] = 1.0 / top_two["mape"].clip(lower=1e-6)
    top_two["weight"] = top_two["weight"] / top_two.groupby("category")["weight"].transform("sum")
    return top_two


def build_ensemble(predictions: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    weights = inverse_mape_weights(scores)
    merged = predictions.merge(weights[["category", "model", "weight"]], on=["category", "model"])
    for column in ["yhat", "yhat_lower", "yhat_upper"]:
        merged[column] = merged[column] * merged["weight"]
    ensemble = (
        merged.groupby(["category", "ds"], as_index=False)[["yhat", "yhat_lower", "yhat_upper"]]
        .sum()
        .sort_values(["category", "ds"])
    )
    ensemble["model"] = "ensemble_top2"
    return ensemble


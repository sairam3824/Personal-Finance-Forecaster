from __future__ import annotations

from pathlib import Path

import pandas as pd

from pff.storage import load_transactions


def load_transaction_frame(db_path: str | Path | None = None) -> pd.DataFrame:
    df = load_transactions(db_path)
    if df.empty:
        return df
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    return df


def monthly_category_spend(transactions: pd.DataFrame) -> pd.DataFrame:
    if transactions.empty:
        return pd.DataFrame(columns=["ds", "category", "y"])

    spend = transactions.loc[transactions["amount"] < 0].copy()
    if spend.empty:
        return pd.DataFrame(columns=["ds", "category", "y"])

    spend["spend"] = -spend["amount"]
    spend["month"] = spend["transaction_date"].dt.to_period("M").dt.to_timestamp("M")
    grouped = (
        spend.groupby(["month", "category"], as_index=False)["spend"].sum()
        .rename(columns={"month": "ds", "spend": "y"})
    )

    min_month = grouped["ds"].min()
    max_month = grouped["ds"].max()
    months = pd.date_range(min_month, max_month, freq="ME")
    categories = sorted(grouped["category"].unique())

    full_index = pd.MultiIndex.from_product(
        [months, categories], names=["ds", "category"]
    ).to_frame(index=False)
    panel = full_index.merge(grouped, on=["ds", "category"], how="left").fillna({"y": 0.0})
    return panel.sort_values(["category", "ds"]).reset_index(drop=True)


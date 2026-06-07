from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import matplotlib.pyplot as plt
    import pandas as pd
    import streamlit as st
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Install dashboard dependencies with `pip install -e \".[app,models]\"` before running Streamlit."
    ) from exc

from pff.backtesting import walk_forward_backtest
from pff.datasets import load_transaction_frame, monthly_category_spend
from pff.forecasting import apply_what_if_adjustments, build_forecast_ensemble, forecast_all_categories
from pff.reports import export_pdf_report
from pff.settings import DEFAULT_DB_PATH, DEFAULT_PDF_PATH
from pff.storage import get_connection, update_manual_categories


@st.cache_data(show_spinner=False)
def load_core_data(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    transactions = load_transaction_frame(db_path)
    panel = monthly_category_spend(transactions)
    return transactions, panel


@st.cache_data(show_spinner=False)
def generate_forecasts(db_path: str, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, panel = load_core_data(db_path)
    predictions = forecast_all_categories(panel, horizon=horizon)
    summary, _ = walk_forward_backtest(panel, months=min(12, max(len(panel["ds"].unique()) - 1, 1)))
    return predictions, summary


def default_ensemble(predictions: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    return build_forecast_ensemble(predictions, scores)


def draw_category_chart(forecast_df: pd.DataFrame, title: str) -> None:
    if forecast_df.empty:
        st.info("No forecast data available yet.")
        return

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for category, group in forecast_df.groupby("category"):
        group = group.sort_values("ds")
        ax.plot(group["ds"], group["yhat"], label=category)
        ax.fill_between(group["ds"], group["yhat_lower"], group["yhat_upper"], alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel("Month")
    ax.set_ylabel("Projected spend")
    ax.legend(loc="upper left", fontsize=8, ncols=2)
    ax.grid(alpha=0.2)
    st.pyplot(fig, use_container_width=True)


def draw_total_chart(forecast_df: pd.DataFrame, monthly_income: float, savings_goal: float) -> None:
    totals = (
        forecast_df.groupby("ds", as_index=False)[["yhat", "yhat_lower", "yhat_upper"]]
        .sum()
        .sort_values("ds")
    )
    if totals.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(totals["ds"], totals["yhat"], color="#1b6ef3", label="Total spend")
    ax.fill_between(totals["ds"], totals["yhat_lower"], totals["yhat_upper"], color="#1b6ef3", alpha=0.15)
    ax.set_title("Total Monthly Spend Forecast")
    ax.grid(alpha=0.2)
    ax.legend()
    st.pyplot(fig, use_container_width=True)

    projected_savings = float((monthly_income * len(totals)) - totals["yhat"].sum())
    progress = 0.0 if savings_goal <= 0 else max(min(projected_savings / savings_goal, 1.0), 0.0)
    col1, col2, col3 = st.columns(3)
    col1.metric("Projected 6M spend", f"{totals['yhat'].sum():,.0f}")
    col2.metric("Projected 6M savings", f"{projected_savings:,.0f}")
    col3.metric("Savings goal progress", f"{progress * 100:.1f}%")
    if savings_goal > 0:
        st.progress(progress)


def save_manual_edits(db_path: str, edited_df: pd.DataFrame, original_df: pd.DataFrame) -> int:
    changed = edited_df.loc[edited_df["category"] != original_df["category"], ["id", "cleaned_description", "category"]]
    if changed.empty:
        return 0
    conn = get_connection(db_path)
    count = update_manual_categories(conn, changed)
    conn.close()
    load_core_data.clear()
    generate_forecasts.clear()
    return count


def main() -> None:
    st.set_page_config(page_title="Personal Finance Forecaster", layout="wide")
    st.title("Personal Finance Forecaster")
    st.caption("Privacy-first forecasting for personal spend, fully local.")

    with st.sidebar:
        db_path = st.text_input("SQLite path", str(DEFAULT_DB_PATH))
        horizon = st.slider("Forecast horizon (months)", min_value=3, max_value=12, value=6)
        monthly_income = st.number_input("Monthly income", min_value=0.0, value=120000.0, step=1000.0)
        savings_goal = st.number_input("6-month savings goal", min_value=0.0, value=200000.0, step=5000.0)

    transactions, panel = load_core_data(db_path)
    if transactions.empty:
        st.info("Import a CSV first with `pff import data/sample/synthetic_bank_statement.csv`.")
        return

    predictions, scores = generate_forecasts(db_path, horizon)
    ensemble = default_ensemble(predictions, scores)

    st.subheader("Scenario controls")
    adjustments = {}
    for category in sorted(ensemble["category"].unique()):
        pct_points = st.slider(
            f"{category} adjustment",
            min_value=-90,
            max_value=150,
            value=0,
            step=5,
        )
        adjustments[category] = pct_points / 100.0

    adjusted = apply_what_if_adjustments(ensemble, adjustments)

    left, right = st.columns([2, 1])
    with left:
        draw_category_chart(adjusted, "6-Month Forecast by Category")
        draw_total_chart(adjusted, monthly_income, savings_goal)
    with right:
        st.subheader("Model selection")
        if scores.empty:
            st.info("Backtest scores are not available yet; using equal-weight ensemble.")
        else:
            st.dataframe(scores, use_container_width=True, hide_index=True)

    st.subheader("Manual category overrides")
    editable = transactions.sort_values("transaction_date", ascending=False).head(200).copy()
    editable["transaction_date"] = editable["transaction_date"].dt.strftime("%Y-%m-%d")
    original = editable[["id", "cleaned_description", "category"]].copy()
    edited = st.data_editor(
        editable[["id", "transaction_date", "description", "amount", "category", "cleaned_description"]],
        use_container_width=True,
        hide_index=True,
        disabled=["id", "transaction_date", "description", "amount", "cleaned_description"],
    )
    if st.button("Save category overrides"):
        changed = save_manual_edits(db_path, edited[["id", "cleaned_description", "category"]], original)
        if changed:
            st.success(f"Saved {changed} manual override(s).")
        else:
            st.info("No category changes detected.")

    st.subheader("Export")
    if st.button("Generate PDF report"):
        output = export_pdf_report(adjusted, DEFAULT_PDF_PATH, monthly_income=monthly_income, savings_goal=savings_goal)
        st.success(f"Saved PDF report to {output}")


if __name__ == "__main__":
    main()

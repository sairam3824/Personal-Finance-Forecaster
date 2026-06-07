from __future__ import annotations

from pathlib import Path

import pandas as pd


def render_backtest_html(
    summary: pd.DataFrame,
    detail: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = f"""
    <html>
      <head>
        <title>Personal Finance Forecaster Backtest</title>
        <style>
          body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; }}
          table {{ border-collapse: collapse; margin-bottom: 24px; width: 100%; }}
          th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
          th {{ background: #f5f5f5; }}
          .note {{ color: #555; }}
        </style>
      </head>
      <body>
        <h1>Backtest Report</h1>
        <p class="note">MAPE is computed with a small epsilon to stay stable on zero-spend months.</p>
        <h2>Summary</h2>
        {summary.to_html(index=False, float_format=lambda value: f"{value:.4f}")}
        <h2>Detail</h2>
        {detail.to_html(index=False, float_format=lambda value: f"{value:.4f}")}
      </body>
    </html>
    """
    output_path.write_text(html, encoding="utf-8")
    return output_path


def export_pdf_report(
    forecast_df: pd.DataFrame,
    output_path: str | Path,
    monthly_income: float = 0.0,
    savings_goal: float = 0.0,
) -> Path:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "reportlab is not installed. Install with `pip install -e \".[app]\"`."
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if "model" in forecast_df.columns:
        ensemble_only = forecast_df.loc[forecast_df["model"].astype(str).str.startswith("ensemble")].copy()
        if not ensemble_only.empty:
            forecast_df = ensemble_only

    totals = (
        forecast_df.groupby("ds", as_index=False)["yhat"]
        .sum()
        .rename(columns={"yhat": "projected_spend"})
        .sort_values("ds")
    )
    total_spend = float(totals["projected_spend"].sum()) if not totals.empty else 0.0
    projected_savings = float((monthly_income * len(totals)) - total_spend)

    pdf = canvas.Canvas(str(output_path), pagesize=letter)
    width, height = letter
    y = height - 50
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(40, y, "Personal Finance Forecaster")
    y -= 24
    pdf.setFont("Helvetica", 11)
    pdf.drawString(40, y, "Six-month spend outlook")
    y -= 24

    for _, row in totals.iterrows():
        pdf.drawString(
            40,
            y,
            f"{row['ds']:%b %Y}: projected spend {row['projected_spend']:.2f}",
        )
        y -= 18
        if y < 80:
            pdf.showPage()
            y = height - 50
            pdf.setFont("Helvetica", 11)

    y -= 12
    pdf.drawString(40, y, f"Monthly income assumption: {monthly_income:.2f}")
    y -= 18
    pdf.drawString(40, y, f"Projected six-month savings: {projected_savings:.2f}")
    y -= 18
    pdf.drawString(40, y, f"Savings goal: {savings_goal:.2f}")
    y -= 18
    status = "on track" if projected_savings >= savings_goal else "below target"
    pdf.drawString(40, y, f"Goal status: {status}")
    pdf.save()
    return output_path

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pff.backtesting import walk_forward_backtest
from pff.categorization import categorise_transactions
from pff.datasets import load_transaction_frame, monthly_category_spend
from pff.forecasting import forecast_with_ensemble, save_forecast_csv
from pff.ingestion import import_csv
from pff.reports import export_pdf_report, render_backtest_html
from pff.settings import DEFAULT_BACKTEST_HTML, DEFAULT_DB_PATH, DEFAULT_FORECAST_CSV, DEFAULT_PDF_PATH
from pff.storage import get_connection, insert_transactions
from pff.sync import plaid_sync


def cmd_import(args: argparse.Namespace) -> int:
    conn = get_connection(args.db)
    imported, config = import_csv(args.csv, preferred_bank=args.bank)
    categorised = categorise_transactions(imported, conn, use_llm=not args.disable_llm).dataframe
    count = insert_transactions(conn, categorised)
    conn.close()
    print(f"Imported {count} transactions using mapping '{config['name']}'.")
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    panel = monthly_category_spend(load_transaction_frame(args.db))
    predictions, scores = forecast_with_ensemble(panel, horizon=args.horizon)
    if predictions.empty:
        print("No forecastable spending data found.")
        return 1
    output = save_forecast_csv(predictions, args.output)
    if scores.empty:
        print(f"Forecast saved to {output}. No backtest scores were available, so an equal-weight ensemble was used.")
    else:
        print(f"Forecast saved to {output}. Ensemble rows were selected from inverse-MAPE backtest scores.")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    forecast_path = Path(args.forecast_csv)
    if not forecast_path.exists():
        raise SystemExit(f"Forecast CSV not found: {forecast_path}")

    forecast_df = pd.read_csv(forecast_path, parse_dates=["ds"])
    output = export_pdf_report(
        forecast_df,
        output_path=args.output,
        monthly_income=args.income,
        savings_goal=args.goal,
    )
    print(f"PDF report saved to {output}.")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    output = plaid_sync(args.output)
    print(f"Plaid sync payload saved to {output}.")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    panel = monthly_category_spend(load_transaction_frame(args.db))
    summary, detail = walk_forward_backtest(panel, months=args.months)
    output = render_backtest_html(summary, detail, args.output)
    print(f"Backtest report saved to {output}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pff", description="Personal Finance Forecaster")
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser("import", help="Import a bank CSV into SQLite.")
    import_parser.add_argument("csv", help="Path to the bank CSV.")
    import_parser.add_argument("--bank", help="Force a bank mapping from configs/banks.yaml.")
    import_parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    import_parser.add_argument("--disable-llm", action="store_true", help="Disable local LLM fallback.")
    import_parser.set_defaults(func=cmd_import)

    forecast_parser = subparsers.add_parser("forecast", help="Generate forecasts from stored transactions.")
    forecast_parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    forecast_parser.add_argument("--horizon", type=int, default=6, help="Forecast horizon in months.")
    forecast_parser.add_argument("--output", default=str(DEFAULT_FORECAST_CSV), help="Forecast CSV output path.")
    forecast_parser.set_defaults(func=cmd_forecast)

    export_parser = subparsers.add_parser("export", help="Export a PDF forecast report.")
    export_parser.add_argument("--forecast-csv", default=str(DEFAULT_FORECAST_CSV), help="Forecast CSV input.")
    export_parser.add_argument("--output", default=str(DEFAULT_PDF_PATH), help="PDF output path.")
    export_parser.add_argument("--income", type=float, default=0.0, help="Monthly income assumption.")
    export_parser.add_argument("--goal", type=float, default=0.0, help="Savings goal for the 6-month window.")
    export_parser.set_defaults(func=cmd_export)

    sync_parser = subparsers.add_parser("sync", help="Explicitly sync Plaid sandbox transactions.")
    sync_parser.add_argument(
        "--output",
        default=str(Path("data") / "plaid_sync.json"),
        help="Where to store the raw Plaid sync payload.",
    )
    sync_parser.set_defaults(func=cmd_sync)

    backtest_parser = subparsers.add_parser("backtest", help="Backtest and emit an HTML report.")
    backtest_parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    backtest_parser.add_argument("--months", type=int, default=12, help="Number of walk-forward months.")
    backtest_parser.add_argument("--output", default=str(DEFAULT_BACKTEST_HTML), help="HTML report path.")
    backtest_parser.set_defaults(func=cmd_backtest)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

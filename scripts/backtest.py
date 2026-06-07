from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd

from pff.backtesting import walk_forward_backtest
from pff.datasets import load_transaction_frame, monthly_category_spend
from pff.reports import render_backtest_html
from pff.settings import DEFAULT_BACKTEST_HTML, DEFAULT_DB_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="Walk-forward backtest for Personal Finance Forecaster.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    parser.add_argument("--months", type=int, default=12, help="Number of trailing months to walk.")
    parser.add_argument("--output", default=str(DEFAULT_BACKTEST_HTML), help="HTML output path.")
    args = parser.parse_args()

    transactions = load_transaction_frame(args.db)
    panel = monthly_category_spend(transactions)
    summary, detail = walk_forward_backtest(panel, months=args.months)
    output = render_backtest_html(summary, detail, Path(args.output))
    print(f"Backtest report saved to {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

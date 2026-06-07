from __future__ import annotations

from pathlib import Path

APP_NAME = "Personal Finance Forecaster"
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
CONFIG_DIR = ROOT_DIR / "configs"
DEFAULT_DB_PATH = DATA_DIR / "pff.sqlite3"
DEFAULT_FORECAST_CSV = REPORTS_DIR / "latest_forecast.csv"
DEFAULT_BACKTEST_HTML = REPORTS_DIR / "backtest.html"
DEFAULT_PDF_PATH = REPORTS_DIR / "forecast_report.pdf"

for path in (DATA_DIR, REPORTS_DIR):
    path.mkdir(parents=True, exist_ok=True)


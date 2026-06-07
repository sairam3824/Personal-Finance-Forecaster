# Personal Finance Forecaster

A local-first Python toolkit for importing bank statements, categorizing personal transactions, forecasting monthly spend, and reviewing model backtests. The app is designed for private personal finance analysis: regular import, forecast, backtest, dashboard, and report workflows run against local files.

## Features

- Import CSV bank statements into SQLite
- Auto-detect supported bank schemas from `configs/banks.yaml`
- Categorize transactions with configurable regex rules
- Reuse manual category corrections through a local mapping table
- Forecast category-level monthly spend with robust baseline fallbacks
- Blend model forecasts with inverse-MAPE ensemble weighting
- Run walk-forward backtests and export HTML results
- Explore forecasts, scenario adjustments, savings goals, and manual overrides in Streamlit
- Export forecast CSV and PDF summaries
- Optionally sync Plaid sandbox data when explicitly configured

## Tech Stack

- Python 3.11+
- pandas, NumPy, PyYAML
- SQLite for local storage
- Streamlit, matplotlib, and reportlab for the dashboard/report extras
- Prophet, LightGBM, PyTorch Lightning, and PyTorch Forecasting as optional model extras
- pytest for tests

## Project Layout

```text
.
├── app.py                         # Streamlit dashboard
├── configs/                       # Bank schemas and category rules
├── data/
│   └── sample/                    # Synthetic sample bank statement
├── reports/                       # Generated forecast/report outputs
├── scripts/                       # Utility scripts
├── src/
│   ├── models/                    # Forecast model wrappers and fallbacks
│   └── pff/                       # CLI, storage, ingestion, forecasting, reports
├── tests/                         # Unit tests
├── pyproject.toml                 # Package metadata and dependencies
├── .gitignore                     # Local/runtime artifacts to keep out of Git
└── LICENSE                        # MIT license
```

## Quick Start

Create a virtual environment and install the project:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[app,dev]"
```

Import the included synthetic statement:

```bash
pff import data/sample/synthetic_bank_statement.csv
```

Generate a forecast:

```bash
pff forecast
```

Run a backtest:

```bash
pff backtest
```

Launch the dashboard:

```bash
streamlit run app.py
```

Run the test suite:

```bash
pytest
```

## Optional Dependencies

The core package works with lightweight baseline forecasting when advanced model packages are not installed.

Install dashboard and PDF/report extras:

```bash
pip install -e ".[app]"
```

Install advanced model extras:

```bash
pip install -e ".[models]"
```

Install Plaid sync support:

```bash
pip install -e ".[sync]"
```

Install everything for development:

```bash
pip install -e ".[app,models,sync,dev]"
```

## CLI Usage

Import a statement:

```bash
pff import path/to/statement.csv
```

Force a specific bank mapping:

```bash
pff import path/to/statement.csv --bank chase
```

Generate a six-month forecast:

```bash
pff forecast --horizon 6 --output reports/latest_forecast.csv
```

Generate an HTML backtest report:

```bash
pff backtest --months 12 --output reports/backtest.html
```

Export a PDF summary from a forecast CSV:

```bash
pff export --income 120000 --goal 200000
```

Run explicit Plaid sandbox sync:

```bash
pff sync --output data/plaid_sync.json
```

## Data Files

Default local paths:

- SQLite database: `data/pff.sqlite3`
- Sample CSV: `data/sample/synthetic_bank_statement.csv`
- Forecast CSV: `reports/latest_forecast.csv`
- Backtest HTML: `reports/backtest.html`
- PDF report: `reports/forecast_report.pdf`

Generated databases, reports, caches, virtual environments, and secrets are excluded by `.gitignore`.

## Configuration

Bank mappings live in `configs/banks.yaml`. Each mapping declares expected headers and the columns used for dates, descriptions, amounts, debits, credits, and references.

Category rules live in `configs/categories.yaml`. Rules are regex patterns matched against cleaned transaction descriptions. Manual category edits are stored in SQLite and reused for future imports with the same cleaned description.

## Privacy

Standard workflows read and write local files only. Plaid sync is opt-in and requires these environment variables:

```bash
PLAID_CLIENT_ID=...
PLAID_SECRET=...
PLAID_ACCESS_TOKEN=...
PLAID_ENV=sandbox
```

Review `SECURITY.md` before enabling sync or connecting real financial data.

## Troubleshooting

If `pff` is not found, activate your virtual environment and reinstall:

```bash
source .venv/bin/activate
pip install -e ".[app,dev]"
```

If advanced model dependencies fail to install, continue with the core app:

```bash
pip install -e ".[app,dev]"
```

If no forecast is generated, import transactions first:

```bash
pff import data/sample/synthetic_bank_statement.csv
```

If the dashboard cannot start, install app extras:

```bash
pip install -e ".[app]"
```

## License

This project is licensed under the MIT License. See `LICENSE` for details.

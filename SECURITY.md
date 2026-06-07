# Security and Privacy

Personal Finance Forecaster is designed to run entirely on your machine.

## Network Policy

- No telemetry
- No analytics
- No remote inference calls
- No cloud storage
- No automatic updates
- No background jobs that contact the network

The application does not make network calls during:

- CSV import
- SQLite storage
- Categorisation rules
- Local LLM inference via `ollama` CLI or MLX CLI
- Model training and forecasting
- Streamlit dashboard usage
- HTML or PDF report generation

## Explicitly Optional Network Access

The only network-capable path is `pff sync`, which is a user-invoked command intended for an explicit Plaid sandbox sync. It is disabled by default, never runs automatically, and should only be used when you intentionally provide sandbox credentials.

## Local Storage

- Transactions and category mappings are stored in a local SQLite database under `data/pff.sqlite3`.
- Imported CSV rows are normalised and stored locally for reproducible backtests.
- Manual overrides are saved locally and never leave the device.

## Operational Guidance

- Review `configs/banks.yaml` before importing production statements.
- Review `configs/categories.yaml` before enabling local LLM fallback.
- If you use Ollama or MLX, keep those models local and avoid remote endpoints.
- Treat generated PDF reports as sensitive financial documents.


from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from pff.config import load_bank_configs


def clean_description(value: str) -> str:
    value = (value or "").strip().lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _normalise_headers(columns: list[str]) -> set[str]:
    return {col.strip().lower() for col in columns}


def detect_bank_config(
    columns: list[str],
    preferred_bank: str | None = None,
) -> dict[str, Any]:
    configs = load_bank_configs()
    if preferred_bank:
        preferred_bank = preferred_bank.strip().lower()
        for config in configs:
            if str(config["name"]).strip().lower() == preferred_bank:
                return config
        raise ValueError(f"Unknown bank mapping: {preferred_bank}")

    normalised_headers = _normalise_headers(columns)
    best_config: dict[str, Any] | None = None
    best_score = -1
    for config in configs:
        headers = {item.strip().lower() for item in config.get("match_headers", [])}
        score = len(headers & normalised_headers)
        if score > best_score:
            best_score = score
            best_config = config
    if not best_config or best_score <= 0:
        raise ValueError("No bank configuration matched the CSV headers.")
    return best_config


def _get_value(row: pd.Series, mapping: dict[str, Any], key: str) -> Any:
    column = mapping.get("columns", {}).get(key)
    if not column:
        return None
    if column in row.index:
        return row[column]
    lowered = {str(item).strip().lower(): item for item in row.index}
    actual = lowered.get(str(column).strip().lower())
    if actual is None:
        return None
    return row[actual]


def _parse_amount(raw_value: Any) -> float:
    if raw_value is None or pd.isna(raw_value):
        return 0.0
    negative = False
    if isinstance(raw_value, str):
        raw_value = raw_value.strip()
        if raw_value.startswith("(") and raw_value.endswith(")"):
            negative = True
            raw_value = raw_value[1:-1]
        raw_value = (
            raw_value.replace(",", "")
            .replace("INR", "")
            .replace("USD", "")
            .replace("$", "")
            .strip()
        )
        suffix = raw_value[-2:].upper()
        if suffix in {"DR", "CR"}:
            negative = suffix == "DR"
            raw_value = raw_value[:-2].strip()
        if raw_value in {"", "-"}:
            return 0.0
    amount = float(raw_value)
    return -abs(amount) if negative else amount


def _signed_amount(row: pd.Series, config: dict[str, Any]) -> float:
    debit = _get_value(row, config, "debit")
    credit = _get_value(row, config, "credit")
    amount = _get_value(row, config, "amount")
    direction = _get_value(row, config, "credit_debit")

    if debit is not None or credit is not None:
        return _parse_amount(credit) - _parse_amount(debit)

    base_amount = _parse_amount(amount)
    if direction is None:
        return base_amount

    debit_values = {str(item).strip().lower() for item in config.get("debit_values", [])}
    credit_values = {str(item).strip().lower() for item in config.get("credit_values", [])}
    direction_value = str(direction).strip().lower()

    if direction_value in debit_values:
        return -abs(base_amount)
    if direction_value in credit_values:
        return abs(base_amount)
    return base_amount


def import_csv(csv_path: str | Path, preferred_bank: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    config = detect_bank_config(df.columns.tolist(), preferred_bank=preferred_bank)
    dayfirst = bool(config.get("dayfirst", False))

    normalised_rows = []
    for _, row in df.iterrows():
        date_raw = _get_value(row, config, "date")
        if pd.isna(date_raw):
            continue
        transaction_date = pd.to_datetime(date_raw, dayfirst=dayfirst, errors="coerce")
        if pd.isna(transaction_date):
            continue

        description = str(_get_value(row, config, "description") or "").strip()
        if not description:
            description = "Unknown transaction"

        normalised_rows.append(
            {
                "source_file": str(csv_path),
                "bank_name": config["name"],
                "account_name": config.get("account_name"),
                "transaction_date": transaction_date.normalize().strftime("%Y-%m-%d"),
                "description": description,
                "cleaned_description": clean_description(description),
                "amount": _signed_amount(row, config),
                "currency": config.get("currency", "USD"),
                "reference": _get_value(row, config, "reference"),
                "raw_row": row.to_dict(),
            }
        )

    result = pd.DataFrame(normalised_rows)
    if result.empty:
        raise ValueError(f"No valid transactions found in {csv_path}.")
    return result, config

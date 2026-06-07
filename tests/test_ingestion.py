from __future__ import annotations

from pathlib import Path

import pytest

from pff.ingestion import detect_bank_config
from pff.ingestion import import_csv


def test_import_csv_for_chase_schema(tmp_path: Path) -> None:
    csv_path = tmp_path / "chase.csv"
    csv_path.write_text(
        "Transaction Date,Description,Amount,Type\n"
        "2025-01-03,Coffee Shop,12.50,DEBIT\n"
        "2025-01-05,Salary,1500.00,CREDIT\n",
        encoding="utf-8",
    )

    imported, config = import_csv(csv_path)

    assert config["name"] == "chase"
    assert imported.shape[0] == 2
    assert imported["amount"].tolist() == [-12.5, 1500.0]
    assert imported["cleaned_description"].tolist() == ["coffee shop", "salary"]


def test_detect_bank_config_rejects_unknown_headers() -> None:
    with pytest.raises(ValueError, match="No bank configuration matched"):
        detect_bank_config(["posted", "memo", "value"])


def test_import_csv_handles_accounting_negative_amounts(tmp_path: Path) -> None:
    csv_path = tmp_path / "bofa.csv"
    csv_path.write_text(
        "Date,Description,Amount\n"
        "2025-01-03,Coffee Shop,(12.50)\n"
        "2025-01-05,Refund,20.00 CR\n",
        encoding="utf-8",
    )

    imported, config = import_csv(csv_path)

    assert config["name"] == "bofa"
    assert imported["amount"].tolist() == [-12.5, 20.0]

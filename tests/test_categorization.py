from __future__ import annotations

import pandas as pd

from pff.categorization import categorise_transactions
from pff.storage import get_connection, load_description_mappings


def test_rule_based_categorization_and_mapping_cache(tmp_path) -> None:
    conn = get_connection(tmp_path / "test.sqlite3")
    df = pd.DataFrame(
        [
            {
                "source_file": "sample.csv",
                "bank_name": "generic_us",
                "account_name": None,
                "transaction_date": "2025-01-01",
                "description": "Swiggy Dinner",
                "cleaned_description": "swiggy dinner",
                "amount": -450.0,
                "currency": "INR",
                "reference": None,
                "raw_row": {},
            }
        ]
    )

    result = categorise_transactions(df, conn, use_llm=False)
    mappings = load_description_mappings(conn)

    assert result.dataframe.loc[0, "category"] == "Dining"
    assert result.dataframe.loc[0, "category_source"] == "rules"
    assert mappings["swiggy dinner"] == "Dining"


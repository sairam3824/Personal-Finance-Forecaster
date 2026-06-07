from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd

from pff.settings import DEFAULT_DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    bank_name TEXT NOT NULL,
    account_name TEXT,
    transaction_date TEXT NOT NULL,
    description TEXT NOT NULL,
    cleaned_description TEXT NOT NULL,
    amount REAL NOT NULL,
    currency TEXT NOT NULL,
    reference TEXT,
    category TEXT NOT NULL,
    category_source TEXT NOT NULL,
    raw_row TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS description_mappings (
    cleaned_description TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(transaction_date);
CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category);
CREATE INDEX IF NOT EXISTS idx_transactions_cleaned_description ON transactions(cleaned_description);
"""


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def load_description_mappings(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute(
        "SELECT cleaned_description, category FROM description_mappings"
    ).fetchall()
    return {row["cleaned_description"]: row["category"] for row in rows}


def upsert_description_mappings(
    conn: sqlite3.Connection,
    mappings: Iterable[tuple[str, str, str]],
) -> None:
    conn.executemany(
        """
        INSERT INTO description_mappings(cleaned_description, category, source, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(cleaned_description) DO UPDATE SET
            category=excluded.category,
            source=excluded.source,
            updated_at=CURRENT_TIMESTAMP
        """,
        list(mappings),
    )
    conn.commit()


def insert_transactions(conn: sqlite3.Connection, transactions: pd.DataFrame) -> int:
    records = []
    for row in transactions.to_dict(orient="records"):
        raw_row = row.pop("raw_row", None)
        records.append(
            (
                row["source_file"],
                row["bank_name"],
                row.get("account_name"),
                row["transaction_date"],
                row["description"],
                row["cleaned_description"],
                float(row["amount"]),
                row["currency"],
                row.get("reference"),
                row["category"],
                row["category_source"],
                json.dumps(raw_row or {}, ensure_ascii=True),
            )
        )
    conn.executemany(
        """
        INSERT INTO transactions(
            source_file, bank_name, account_name, transaction_date, description,
            cleaned_description, amount, currency, reference, category,
            category_source, raw_row
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        records,
    )
    conn.commit()
    return len(records)


def load_transactions(db_path: str | Path | None = None) -> pd.DataFrame:
    conn = get_connection(db_path)
    query = """
    SELECT
        id,
        source_file,
        bank_name,
        account_name,
        transaction_date,
        description,
        cleaned_description,
        amount,
        currency,
        reference,
        category,
        category_source,
        created_at
    FROM transactions
    ORDER BY transaction_date, id
    """
    df = pd.read_sql_query(query, conn, parse_dates=["transaction_date", "created_at"])
    conn.close()
    return df


def update_manual_categories(
    conn: sqlite3.Connection,
    overrides: pd.DataFrame,
) -> int:
    updates = []
    mapping_updates = []
    for row in overrides.to_dict(orient="records"):
        updates.append((row["category"], "manual", int(row["id"])))
        mapping_updates.append((row["cleaned_description"], row["category"], "manual"))
    conn.executemany(
        """
        UPDATE transactions
        SET category=?, category_source=?
        WHERE id=?
        """,
        updates,
    )
    upsert_description_mappings(conn, mapping_updates)
    conn.commit()
    return len(updates)


from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "sample" / "synthetic_bank_statement.csv"


def main() -> int:
    rng = np.random.default_rng(7)
    rows = []
    months = pd.date_range("2023-01-01", "2025-12-31", freq="MS")

    for month_start in months:
        year = month_start.year
        month = month_start.month

        rows.append({"date": f"{year}-{month:02d}-01", "description": "Acme Payroll Salary", "amount": 145000.0})
        rows.append({"date": f"{year}-{month:02d}-03", "description": "Sunrise Apartments Rent", "amount": -42000.0})
        rows.append({"date": f"{year}-{month:02d}-05", "description": "Netflix Subscription", "amount": -649.0})
        rows.append({"date": f"{year}-{month:02d}-08", "description": "City Power Electric Bill", "amount": -2650.0 + rng.normal(0, 180)})
        rows.append({"date": f"{year}-{month:02d}-10", "description": "Fiber Broadband Internet", "amount": -1199.0})
        rows.append({"date": f"{year}-{month:02d}-12", "description": "BigBasket Grocery Order", "amount": -4200.0 + rng.normal(0, 400)})
        rows.append({"date": f"{year}-{month:02d}-16", "description": "Trader Joe Grocery Run", "amount": -3100.0 + rng.normal(0, 350)})
        rows.append({"date": f"{year}-{month:02d}-18", "description": "Swiggy Dinner", "amount": -1650.0 + rng.normal(0, 250)})
        rows.append({"date": f"{year}-{month:02d}-22", "description": "Amazon Shopping", "amount": -2800.0 + rng.normal(0, 900)})
        rows.append({"date": f"{year}-{month:02d}-24", "description": "Shell Fuel Station", "amount": -2300.0 + rng.normal(0, 300)})

        if month in {3, 6, 9, 12}:
            rows.append({"date": f"{year}-{month:02d}-26", "description": "MakeMyTrip Flight Booking", "amount": -14500.0 + rng.normal(0, 2500)})
        if month in {5, 11}:
            rows.append({"date": f"{year}-{month:02d}-27", "description": "Health Pharmacy", "amount": -1850.0 + rng.normal(0, 300)})
        if month in {2, 8}:
            rows.append({"date": f"{year}-{month:02d}-28", "description": "BookMyShow Movie Night", "amount": -1200.0 + rng.normal(0, 180)})

    statement = pd.DataFrame(rows)
    statement["amount"] = statement["amount"].round(2)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    statement.to_csv(OUTPUT, index=False)
    print(f"Synthetic data written to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


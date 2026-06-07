from __future__ import annotations

import json
import os
from pathlib import Path


def plaid_sync(output_path: str | Path) -> Path:
    try:
        import requests
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "requests is not installed. Install with `pip install -e \".[sync]\"`."
        ) from exc

    client_id = os.getenv("PLAID_CLIENT_ID")
    secret = os.getenv("PLAID_SECRET")
    access_token = os.getenv("PLAID_ACCESS_TOKEN")
    environment = os.getenv("PLAID_ENV", "sandbox")

    if not all([client_id, secret, access_token]):
        raise RuntimeError("PLAID_CLIENT_ID, PLAID_SECRET, and PLAID_ACCESS_TOKEN are required.")

    host = "https://sandbox.plaid.com" if environment == "sandbox" else "https://development.plaid.com"
    response = requests.post(
        f"{host}/transactions/sync",
        json={
            "client_id": client_id,
            "secret": secret,
            "access_token": access_token,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


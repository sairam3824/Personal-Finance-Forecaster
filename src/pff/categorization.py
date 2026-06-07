from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Iterable

import pandas as pd

from pff.config import load_category_rules
from pff.storage import load_description_mappings, upsert_description_mappings


@dataclass
class CategorizationResult:
    dataframe: pd.DataFrame
    learned_mappings: list[tuple[str, str, str]]


class LocalLLMCategorizer:
    def __init__(self, categories: Iterable[str]) -> None:
        self.categories = list(categories)

    def available_backend(self) -> str | None:
        if shutil.which("ollama"):
            return "ollama"
        if (shutil.which("python") or shutil.which("python3")) and find_spec("mlx_lm"):
            return "mlx"
        return None

    def classify(self, description: str) -> str | None:
        backend = self.available_backend()
        if not backend:
            return None
        prompt = (
            "Classify this bank transaction into exactly one category from the list.\n"
            f"Categories: {', '.join(self.categories)}\n"
            f"Transaction: {description}\n"
            "Return JSON with a single key named category."
        )

        try:
            if backend == "ollama":
                completed = subprocess.run(
                    ["ollama", "run", "phi3:mini", prompt],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                payload = completed.stdout.strip()
            else:
                completed = subprocess.run(
                    [
                        shutil.which("python3") or shutil.which("python"),
                        "-m",
                        "mlx_lm.generate",
                        "--prompt",
                        prompt,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                payload = completed.stdout.strip().splitlines()[-1]
            parsed = json.loads(payload)
            category = str(parsed.get("category", "")).strip()
            return category if category in self.categories else None
        except Exception:
            return None


def _rule_match(description: str, rules: dict[str, list[str]]) -> str | None:
    for category, patterns in rules.items():
        for pattern in patterns:
            if pd.notna(description) and pd.Series([description]).str.contains(
                pattern, case=False, regex=True
            ).iloc[0]:
                return category
    return None


def categorise_transactions(
    df: pd.DataFrame,
    conn,
    use_llm: bool = True,
) -> CategorizationResult:
    rules = load_category_rules()
    cached = load_description_mappings(conn)
    llm = LocalLLMCategorizer(rules.keys()) if use_llm else None
    learned_mappings: list[tuple[str, str, str]] = []

    categories = []
    sources = []
    for row in df.to_dict(orient="records"):
        cleaned = row["cleaned_description"]
        category = cached.get(cleaned)
        source = "memory"

        if not category:
            category = _rule_match(cleaned, rules)
            source = "rules"

        if not category and llm:
            category = llm.classify(row["description"])
            source = "llm"

        if not category:
            category = "Uncategorized"
            source = "fallback"

        categories.append(category)
        sources.append(source)
        learned_mappings.append((cleaned, category, source))

    categorised = df.copy()
    categorised["category"] = categories
    categorised["category_source"] = sources
    upsert_description_mappings(conn, learned_mappings)
    return CategorizationResult(dataframe=categorised, learned_mappings=learned_mappings)


from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[SKIP] Missing: {path}")
        return None
    return pd.read_csv(path, low_memory=False)


def report_csv(
    name: str,
    df: pd.DataFrame,
    id_col: str | None = None,
) -> None:
    dup_rows = int(df.duplicated().sum())
    null_counts = df.isna().sum()
    top_nulls = {k: int(v) for k, v in null_counts[null_counts > 0].items()}

    print(f"\n=== {name} ({len(df)} rows, {len(df.columns)} cols) ===")
    print(f"  Exact duplicate rows: {dup_rows}")

    if id_col and id_col in df.columns:
        id_nulls = int(df[id_col].isna().sum())
        id_dups = int(df[id_col].duplicated().sum())
        print(f"  {id_col} -> nulls: {id_nulls}, duplicates: {id_dups}")
    elif id_col:
        print(f"  [WARN] id_col '{id_col}' not found. Columns: {list(df.columns)}")

    print(f"  Nulls by column: {top_nulls if top_nulls else 'none'}")


def check_foreign_key(
    child_name: str,
    child_df: pd.DataFrame | None,
    child_col: str,
    parent_name: str,
    parent_df: pd.DataFrame | None,
    parent_col: str,
) -> None:
    if child_df is None or parent_df is None:
        return
    if child_col not in child_df.columns or parent_col not in parent_df.columns:
        print(
            f"  [WARN] FK check skipped ({child_name}.{child_col} -> "
            f"{parent_name}.{parent_col}): column missing"
        )
        return

    valid_keys = set(parent_df[parent_col].dropna().unique())
    child_vals = child_df[child_col].dropna()
    orphan_count = int((~child_vals.isin(valid_keys)).sum())
    print(
        f"  FK {child_name}.{child_col} -> {parent_name}.{parent_col}: "
        f"{orphan_count} orphan rows"
    )


def report_json(name: str, path: Path) -> Any:
    if not path.exists():
        print(f"\n=== {name} ===\n  [SKIP] Missing: {path}")
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== {name} ===")
    if isinstance(data, list):
        print(f"  Type: list, items: {len(data)}")
        if data and isinstance(data[0], dict):
            print(f"  Sample keys: {list(data[0].keys())}")
    elif isinstance(data, dict):
        print(f"  Type: dict, keys: {list(data.keys())}")
        for k, v in data.items():
            if isinstance(v, list):
                print(f"    - {k}: list of {len(v)} items")
    return data


def validate_all(cleaned_dir: Path = Path("data/cleaned")) -> None:
    csv_specs = {
        "anomaly_truth.csv": None,
        "customers.csv": "customer_id",
        "interactions.csv": "interaction_id",
        "orders.csv": "order_id",
        "restaurants.csv": "restaurant_id",
        "tickets.csv": "ticket_id",
    }

    dfs: dict[str, pd.DataFrame | None] = {}
    for fname, id_col in csv_specs.items():
        df = load_csv_safe(cleaned_dir / fname)
        dfs[fname] = df
        if df is not None:
            report_csv(fname, df, id_col=id_col)

    print("\n=== Foreign-Key / Integrity Checks ===")
    check_foreign_key(
        "orders.csv", dfs["orders.csv"], "customer_id",
        "customers.csv", dfs["customers.csv"], "customer_id",
    )
    check_foreign_key(
        "orders.csv", dfs["orders.csv"], "restaurant_id",
        "restaurants.csv", dfs["restaurants.csv"], "restaurant_id",
    )

    report_json("golden_set.json", cleaned_dir / "golden_set.json")
    report_json("help_center.json", cleaned_dir / "help_center.json")


if __name__ == "__main__":
    validate_all()

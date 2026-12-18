#cleaning part

from __future__ import annotations
import warnings
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "undefined", "-"}


def to_snake_case(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        s = df[col].astype("string").str.strip()
        s = s.replace(r"\s+", " ", regex=True)
        s = s.mask(s.str.lower().isin(NULL_TOKENS), pd.NA)
        df[col] = s
    return df


def parse_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    date_hints = ("date", "time", "timestamp", "created", "updated", "at")
    for col in df.columns:
        if any(h in col for h in date_hints) and df[col].dtype == "string":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                parsed = pd.to_datetime(df[col], errors="coerce", utc=True,format="mixed",)
            # Sirf tab replace karein jab kam se kam kuch valid dates mili hon
            if parsed.notna().sum() > 0:
                df[col] = parsed
    return df


def coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            cleaned = (
                df[col]
                .astype("string")
                .str.replace(r"[^\d.\-]", "", regex=True)
            )
            df[col] = pd.to_numeric(cleaned, errors="coerce")
    return df


def load_and_clean_csv(
    path: Path,
    subset_dedup: list[str] | None = None,
    numeric_cols: list[str] | None = None,
    drop_null_keys: list[str] | None = None,
    keep_truth_intact: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [to_snake_case(c) for c in df.columns]
    df = clean_strings(df)
    df = parse_date_columns(df)

    if numeric_cols:
        df = coerce_numeric_columns(df, numeric_cols)

    if not keep_truth_intact:
        if drop_null_keys:
            existing = [c for c in drop_null_keys if c in df.columns]
            if existing:
                df = df.dropna(subset=existing)

        if subset_dedup:
            existing = [c for c in subset_dedup if c in df.columns]
            df = df.drop_duplicates(subset=existing or None, keep="first")
        else:
            df = df.drop_duplicates(keep="first")
    else:
        df = df.drop_duplicates(keep="first")

    return df.reset_index(drop=True)


def clean_json_records(data: Any) -> Any:
    if isinstance(data, dict):
        cleaned = {}
        for k, v in data.items():
            key = to_snake_case(str(k))
            cleaned[key] = clean_json_records(v)
        return cleaned
    if isinstance(data, list):
        seen = set()
        result = []
        for item in data:
            cleaned_item = clean_json_records(item)
            fp = json.dumps(cleaned_item, sort_keys=True, ensure_ascii=False, default=str)
            if fp not in seen:
                seen.add(fp)
                result.append(cleaned_item)
        return result
    if isinstance(data, str):
        val = re.sub(r"\s+", " ", data.strip())
        return None if val.lower() in NULL_TOKENS else val
    return data


def clean_all(data_dir: Path = Path("data"), out_dir: Path = Path("data/cleaned")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_specs: dict[str, dict[str, Any]] = {
        "anomaly_truth.csv": {
            "keep_truth_intact": True,
        },
        "customers.csv": {
            "drop_null_keys": ["customer_id"],
            "subset_dedup": ["customer_id"],
        },
        "interactions.csv": {
            "drop_null_keys": ["interaction_id"],
            "subset_dedup": ["interaction_id"],
        },
        "orders.csv": {
            "drop_null_keys": ["order_id"],
            "subset_dedup": ["order_id"],
            "numeric_cols": ["total_amount", "subtotal", "tax", "tip", "delivery_fee", "discount"],
        },
        "restaurants.csv": {
            "drop_null_keys": ["restaurant_id"],
            "subset_dedup": ["restaurant_id"],
            "numeric_cols": ["rating", "avg_delivery_time", "min_order"],
        },
        "tickets.csv": {
            "drop_null_keys": ["ticket_id"],
            "subset_dedup": ["ticket_id"],
        },
    }

    for filename, cfg in csv_specs.items():
        src_path = data_dir / filename
        if not src_path.exists():
            print(f"[SKIP] {src_path} not found")
            continue
        df_clean = load_and_clean_csv(src_path, **cfg)
        dst_path = out_dir / filename
        df_clean.to_csv(dst_path, index=False)
        print(f"[OK] {filename} -> {dst_path} ({len(df_clean)} rows, {len(df_clean.columns)} cols)")

    for json_name in ("golden_set.json", "help_center.json"):
        src_path = data_dir / json_name
        if not src_path.exists():
            print(f"[SKIP] {src_path} not found")
            continue
        raw = json.loads(src_path.read_text(encoding="utf-8"))
        cleaned = clean_json_records(raw)
        dst_path = out_dir / json_name
        dst_path.write_text(
            json.dumps(cleaned, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[OK] {json_name} -> {dst_path}")


if __name__ == "__main__":
    clean_all()

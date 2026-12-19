from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

LEAKAGE_COLS = {"refund_issued"}


def load_or_create_splits(
    data_dir: Path,
    test_size: float = 0.2,
    random_state: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    if train_path.exists() and test_path.exists():
        return pd.read_csv(train_path), pd.read_csv(test_path)

    cleaned_orders = data_dir / "cleaned" / "orders.csv"
    source_path = cleaned_orders if cleaned_orders.exists() else (data_dir / "orders.csv")
    df = pd.read_csv(source_path)

    stratify_col = df["cancelled"] if "cancelled" in df.columns else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_df, test_df


def drop_leakage_columns(df: pd.DataFrame, extra_drop: set[str] | None = None) -> pd.DataFrame:
    cols_to_drop = set(LEAKAGE_COLS)
    if extra_drop:
        cols_to_drop |= extra_drop
    return df.drop(columns=[c for c in cols_to_drop if c in df.columns])


def save_imputed_splits(
    train_imputed: pd.DataFrame,
    test_imputed: pd.DataFrame,
    data_dir: Path,
) -> None:
    train_imputed.to_csv(data_dir / "train_imputed.csv", index=False)
    test_imputed.to_csv(data_dir / "test_imputed.csv", index=False)
def build_features(df, freq_counts=None):
    out = df.copy()
    if "items_count" not in out.columns:
        out["items_count"] = out["items"] if "items" in out.columns else 0
    if "order_dow" not in out.columns:
        out["order_dow"] = 0
    if "order_hour" not in out.columns:
        out["order_hour"] = 12
    if "payment_mode" not in out.columns:
        out["payment_mode"] = "upi"
    if "is_weekend" not in out.columns:
        out["is_weekend"] = 0
    if freq_counts:
        for col, mapping in freq_counts.items():
            if col in out.columns:
                out[f"{col}_freq"] = out[col].map(mapping).fillna(0.0)
    return out



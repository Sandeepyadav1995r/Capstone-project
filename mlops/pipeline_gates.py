from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error


@dataclass
class GateResult:
    name: str
    passed: bool
    reasons: list[str]


def data_quality_gate(
    train_df: pd.DataFrame,
    expected_feature_count: int,
    target_col: str = "cancelled",
    min_minority_share: float = 0.05,
) -> GateResult:
    reasons: list[str] = []
    if target_col not in train_df.columns:
        return GateResult("data_quality", False, [f"Missing target column: {target_col}"])

    y = train_df[target_col]
    unique_vals = set(y.dropna().unique().tolist())
    if not unique_vals.issubset({0, 1, 0.0, 1.0}) or len(unique_vals) != 2:
        reasons.append(f"Target {target_col} is not binary: {sorted(unique_vals)}")

    feature_cols = [c for c in train_df.columns if c != target_col and c != "eta_minutes"]
    if len(feature_cols) != expected_feature_count:
        reasons.append(f"Feature count {len(feature_cols)} != expected {expected_feature_count}")

    imputed = train_df[feature_cols].copy()
    for col in imputed.columns:
        if pd.api.types.is_numeric_dtype(imputed[col]):
            imputed[col] = imputed[col].fillna(imputed[col].median())
        else:
            mode_val = imputed[col].mode(dropna=True)
            imputed[col] = imputed[col].fillna(mode_val.iloc[0] if len(mode_val) else "missing")

    if imputed.isna().any().any():
        reasons.append("Missing values remain after imputation")

    const_cols = [c for c in imputed.columns if imputed[c].nunique(dropna=False) <= 1]
    if const_cols:
        reasons.append(f"Constant feature(s) detected: {const_cols}")

    pos_rate = float((y == 1).mean())
    minority_share = min(pos_rate, 1.0 - pos_rate)
    if minority_share < min_minority_share:
        reasons.append(f"Minority class share {minority_share:.4f} < {min_minority_share:.4f}")

    return GateResult("data_quality", len(reasons) == 0, reasons or ["OK"])


def model_gate(
    eta_rmse: float,
    baseline_eta_rmse: float,
    pr_auc: float,
    positive_rate: float,
    probs: np.ndarray,
) -> GateResult:
    reasons: list[str] = []
    target_rmse = baseline_eta_rmse * 0.70
    if eta_rmse > target_rmse:
        reasons.append(f"ETA RMSE {eta_rmse:.4f} not >=30% below baseline {baseline_eta_rmse:.4f}")
    if pr_auc < 2.0 * positive_rate:
        reasons.append(f"PR-AUC {pr_auc:.4f} < 2x positive rate {2.0 * positive_rate:.4f}")
    if np.isnan(probs).any():
        reasons.append("Predicted probabilities contain NaN")
    return GateResult("model", len(reasons) == 0, reasons or ["OK"])


def output_gate(cancel_labels: np.ndarray, eta_preds: np.ndarray) -> GateResult:
    reasons: list[str] = []
    uniq = set(np.unique(cancel_labels).tolist())
    if not uniq.issubset({0, 1}):
        reasons.append(f"Cancel labels outside {{0, 1}}: {sorted(uniq)}")
    if np.any(eta_preds <= 0) or np.isnan(eta_preds).any():
        reasons.append("ETA predictions must all be strictly positive and finite")
    return GateResult("output", len(reasons) == 0, reasons or ["OK"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test-path", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--expected-features", type=int, default=9)
    parser.add_argument("--baseline-eta-rmse", type=float, default=12.0)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_path)
    test_df = pd.read_csv(args.test_path)
    if "eta_minutes" not in test_df.columns:
        orders_p = Path("data/cleaned/orders.csv")
        if orders_p.exists():
            orders_df = pd.read_csv(orders_p)
            if "order_id" in test_df.columns and "order_id" in orders_df.columns and "delivery_time_min" in orders_df.columns:
                test_df = test_df.merge(orders_df[["order_id", "delivery_time_min"]], on="order_id", how="left", suffixes=("", "_orders"))
                col = "delivery_time_min_orders" if "delivery_time_min_orders" in test_df.columns else "delivery_time_min"
                test_df["eta_minutes"] = test_df[col]
            elif "delivery_time_min" in orders_df.columns and len(orders_df) == len(test_df):
                test_df["eta_minutes"] = orders_df["delivery_time_min"].values

    import __main__
    from src.features import build_features
    setattr(__main__, "build_features", build_features)

    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = float(json.loads(Path("models/cancel_threshold.json").read_text())["threshold"])

    eta_preds = np.asarray(eta_pipe.predict(test_df), dtype=float)
    probs = np.asarray(cancel_pipe.predict_proba(test_df)[:, 1], dtype=float)
    labels = (probs >= threshold).astype(int)

    valid_mask = test_df["eta_minutes"].notna()
    if not valid_mask.all():
        test_df = test_df.loc[valid_mask].reset_index(drop=True)
        eta_preds = eta_preds[valid_mask.to_numpy()]
        probs = probs[valid_mask.to_numpy()]
        labels = labels[valid_mask.to_numpy()]
    eta_rmse = float(root_mean_squared_error(test_df["eta_minutes"], eta_preds))
    pos_rate = float(test_df["cancelled"].mean())
    pr_auc = float(average_precision_score(test_df["cancelled"], probs))

    gates = [
        data_quality_gate(train_df, expected_feature_count=args.expected_features),
        model_gate(eta_rmse, args.baseline_eta_rmse, pr_auc, pos_rate, probs),
        output_gate(labels, eta_preds),
    ]

    all_passed = True
    for g in gates:
        status = "PASS" if g.passed else "FAIL"
        print(f"[{status}] {g.name}: {g.reasons}")
        if not g.passed:
            all_passed = False
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())

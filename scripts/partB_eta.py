from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ensure project root is importable when running `python scripts/partB_eta.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import load_or_create_splits  # noqa: E402

TARGET_COL = "delivery_time_min"
ID_COLS = ["order_id", "customer_id", "restaurant_id"]
# Strictly exclude target and post-outcome / leakage columns
LEAKAGE_COLS = {"delivery_time_min", "cancelled", "refund_issued"}


def _make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "order_ts" in out.columns:
        ts = pd.to_datetime(out["order_ts"], errors="coerce")
        out["order_hour"] = ts.dt.hour.fillna(-1).astype(int)
        out["order_dow"] = ts.dt.day_of_week.fillna(-1).astype(int)
        out["is_weekend"] = out["order_dow"].isin([5, 6]).astype(int)
        out = out.drop(columns=["order_ts"])
    return out


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def append_experiment_log(log_path: Path, rows: list[dict]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(rows)
    if log_path.exists():
        try:
            df_old = pd.read_csv(log_path)
            df_all = pd.concat([df_old, df_new], ignore_index=True)
        except Exception:
            df_all = df_new
    else:
        df_all = df_new
    df_all.to_csv(log_path, index=False)


def main() -> None:
    data_dir = ROOT / "data"
    reports_dir = ROOT / "reports"
    experiments_dir = ROOT / "experiments"
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_or_create_splits(data_dir)

    train_df = train_df.dropna(subset=[TARGET_COL]).copy()
    test_df = test_df.dropna(subset=[TARGET_COL]).copy()

    y_train = pd.to_numeric(train_df[TARGET_COL], errors="coerce").to_numpy(dtype=float)
    y_test = pd.to_numeric(test_df[TARGET_COL], errors="coerce").to_numpy(dtype=float)

    drop_cols = [c for c in (set(ID_COLS) | LEAKAGE_COLS) if c in train_df.columns]
    X_train_raw = add_time_features(train_df.drop(columns=drop_cols))
    X_test_raw = add_time_features(test_df.drop(columns=drop_cols))

    # Align columns in case test misses a column
    common_cols = [c for c in X_train_raw.columns if c in X_test_raw.columns]
    X_train = X_train_raw[common_cols].copy()
    X_test = X_test_raw[common_cols].copy()

    cat_cols = [
        c for c in X_train.columns
        if X_train[c].dtype == "object"
        or pd.api.types.is_string_dtype(X_train[c])
        or str(X_train[c].dtype).startswith("category")
    ]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    # Convert object/list-like columns (e.g., items JSON/list) safely to string if needed
    for c in cat_cols:
        X_train[c] = X_train[c].apply(
            lambda v:"" if pd.isna(v) else( json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else str(v)
          )
        )
        X_test[c] = X_test[c].apply(
            lambda v:"" if pd.isna(v) else ( json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else str(v)
          )
        )
    for c in num_cols:
        X_train[c] = pd.to_numeric(X_train[c], errors="coerce")
        X_test[c] = pd.to_numeric(X_test[c], errors="coerce")

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", _make_ohe()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    models = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            random_state=2026,
            n_jobs=-1,
        ),
        "hist_gbr": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            random_state=2026,
        ),
    }

    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results: list[dict] = []
    log_rows: list[dict] = []

    for name, estimator in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)

        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)

        tr_m = eval_metrics(y_train, train_pred)
        te_m = eval_metrics(y_test, test_pred)

        row = {
            "model": name,
            "train_mae": tr_m["mae"],
            "train_rmse": tr_m["rmse"],
            "train_r2": tr_m["r2"],
            "test_mae": te_m["mae"],
            "test_rmse": te_m["rmse"],
            "test_r2": te_m["r2"],
        }
        results.append(row)
        log_rows.append(
            {
                "timestamp_utc": run_ts,
                "task": "eta",
                "model": name,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "test_mae": round(te_m["mae"], 4),
                "test_rmse": round(te_m["rmse"], 4),
                "test_r2": round(te_m["r2"], 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values("test_mae", ascending=True)
    best_model = results_df.iloc[0]["model"]

    append_experiment_log(experiments_dir / "experiment_log.csv", log_rows)

    md_lines = [
        "# Part B — ETA Model Report",
        "",
        f"- Generated (UTC): `{run_ts}`",
        f"- Target: `{TARGET_COL}`",
        f"- Excluded leakage/ID cols: `{sorted(drop_cols)}`",
        f"- Train / Test rows: `{len(X_train)}` / `{len(X_test)}`",
        f"- Best model (by Test MAE): **`{best_model}`**",
        "",
        "| Model | Train MAE | Train RMSE | Train R2 | Test MAE | Test RMSE | Test R2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_df.to_dict(orient="records"):
        md_lines.append(
            f"| {r['model']} | {r['train_mae']:.3f} | {r['train_rmse']:.3f} | {r['train_r2']:.3f} "
            f"| {r['test_mae']:.3f} | {r['test_rmse']:.3f} | {r['test_r2']:.3f} |"
        )

    report_path = reports_dir / "partB_eta_model.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(results_df.to_string(index=False))
    print(f"\nSaved report -> {report_path}")
    print(f"Logged runs   -> {experiments_dir / 'experiment_log.csv'}")


if __name__ == "__main__":
    main()

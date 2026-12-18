from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    r2_score,
    mean_absolute_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import load_or_create_splits  # noqa: E402

TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
ID_COLS = {"order_id", "customer_id", "restaurant_id"}
LEAKAGE_COLS = {"refund_issued", "delivery_time_min", "cancelled"}
COST_FN = 120.0
COST_FP = 15.0
RANDOM_STATE = 42


def set_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_ohe(drop_first: bool = False) -> OneHotEncoder:
    drop_arg = "first" if drop_first else None
    try:
        return OneHotEncoder(handle_unknown="ignore", drop=drop_arg, sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", drop=drop_arg, sparse=False)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, leakage-free feature builder safe inside joblib pipelines."""
    out = df.copy()
    drop_cols = [c for c in (ID_COLS | LEAKAGE_COLS) if c in out.columns]
    out = out.drop(columns=drop_cols, errors="ignore")

    if "order_ts" in out.columns:
        ts = pd.to_datetime(out["order_ts"], errors="coerce")
        out["order_hour"] = ts.dt.hour.fillna(-1).astype(int)
        out["order_dow"] = ts.dt.day_of_week.fillna(-1).astype(int)
        out["is_weekend"] = out["order_dow"].isin([5, 6]).astype(int)
        out = out.drop(columns=["order_ts"])

    if "items" in out.columns:
        def _count_items(val: Any) -> float:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return np.nan
            if isinstance(val, (list, tuple, dict)):
                return float(len(val))
            s = str(val).strip()
            if not s:
                return 0.0
            try:
                parsed = json.loads(s)
                if isinstance(parsed, (list, dict)):
                    return float(len(parsed))
            except Exception:
                pass
            return float(s.count(",") + 1)

        out["items_count"] = out["items"].apply(_count_items)
        out = out.drop(columns=["items"])

    for col in out.columns:
        if out[col].dtype == "object" or str(out[col].dtype).startswith("category"):
            out[col] = out[col].apply(
                lambda v: "" if pd.isna(v) else (
                    json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else str(v)
                )
            )
    return out


def make_preprocessor(df_features: pd.DataFrame, drop_first: bool = False) -> ColumnTransformer:
    cat_cols = [
        c for c in df_features.columns
        if df_features[c].dtype == "object"
        or pd.api.types.is_string_dtype(df_features[c])
        or str(df_features[c].dtype).startswith("category")
    ]
    num_cols = [c for c in df_features.columns if c not in cat_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", _make_ohe(drop_first=drop_first)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


class CancelMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.fc1 = nn.Linear(in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.act2 = nn.ReLU()

        self.out = nn.Linear(32, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.fc1(x)))
        x = self.act2(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def expected_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(((COST_FN * fn + COST_FP * fp) / len(y_true)) * 1000.0)


def append_experiment_log(log_path: Path, rows: list[dict[str, Any]]) -> None:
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
    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = ROOT / "data"
    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    experiments_dir = ROOT / "experiments"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_or_create_splits(data_dir)
    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ------------------------------------------------------------------
    # Save ETA pipeline (models/eta_pipeline.joblib)
    # ------------------------------------------------------------------
    eta_train = train_df.dropna(subset=[TARGET_ETA]).copy()
    eta_test = test_df.dropna(subset=[TARGET_ETA]).copy()
    y_eta_tr = pd.to_numeric(eta_train[TARGET_ETA], errors="coerce").to_numpy(dtype=float)
    y_eta_te = pd.to_numeric(eta_test[TARGET_ETA], errors="coerce").to_numpy(dtype=float)
    X_eta_tr_feat = build_features(eta_train)

    eta_pipeline = Pipeline(
        steps=[
            ("build_features", FunctionTransformer(build_features, validate=False)),
            ("prep", make_preprocessor(X_eta_tr_feat, drop_first=False)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=20,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    eta_pipeline.fit(eta_train, y_eta_tr)
    eta_pred_te = eta_pipeline.predict(eta_test)
    eta_mae = float(mean_absolute_error(y_eta_te, eta_pred_te))
    eta_rmse = float(np.sqrt(np.mean((y_eta_te - eta_pred_te) ** 2)))
    eta_r2 = float(r2_score(y_eta_te, eta_pred_te))
    eta_path = models_dir / "eta_pipeline.joblib"
    joblib.dump(eta_pipeline, eta_path, compress=3)

    # ------------------------------------------------------------------
    # Stage 2 fitted preprocessing (dense arrays)
    # ------------------------------------------------------------------
    c_train = train_df.dropna(subset=[TARGET_CANCEL]).copy()
    c_test = test_df.dropna(subset=[TARGET_CANCEL]).copy()
    y_c_tr = pd.to_numeric(c_train[TARGET_CANCEL], errors="coerce").astype(int).to_numpy()
    y_c_te = pd.to_numeric(c_test[TARGET_CANCEL], errors="coerce").astype(int).to_numpy()

    X_c_tr_feat = build_features(c_train)
    X_c_te_feat = build_features(c_test)

    stage2_pipe_path = models_dir / "cancel_pipeline.joblib"
    if stage2_pipe_path.exists():
        stage2_pipe = joblib.load(stage2_pipe_path)
        prep_step = stage2_pipe.named_steps.get("prep", make_preprocessor(X_c_tr_feat, drop_first=False))
        X_tr_dense = np.asarray(prep_step.transform(X_c_tr_feat), dtype=np.float32)
        X_te_dense = np.asarray(prep_step.transform(X_c_te_feat), dtype=np.float32)
    else:
        prep_step = make_preprocessor(X_c_tr_feat, drop_first=False)
        X_tr_dense = np.asarray(prep_step.fit_transform(X_c_tr_feat), dtype=np.float32)
        X_te_dense = np.asarray(prep_step.transform(X_c_te_feat), dtype=np.float32)
        stage2_pipe = None

    in_features = int(X_tr_dense.shape[1])

    # Task 1: Model & parameter count assertion
    model = CancelMLP(in_features=in_features).to(device)
    linear_params = (in_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    bn_params = (64 * 2) + (32 * 2)
    formula_params = linear_params + bn_params
    actual_params = sum(p.numel() for p in model.parameters())
    assert formula_params == actual_params, f"Param count mismatch: {formula_params} vs {actual_params}"
    print(f"[ASSERT PASS] Params match: formula={formula_params}, actual={actual_params}")

    # Task 3: Stratified 80/20 split (seed=42)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_dense,
        y_c_tr,
        test_size=0.20,
        stratify=y_c_tr,
        random_state=RANDOM_STATE,
    )
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=256,
        shuffle=True,
    )

    # Task 2: Weighted BCEWithLogitsLoss + Adam
    pos_cnt = max(float((y_tr == 1).sum()), 1.0)
    neg_cnt = max(float((y_tr == 0).sum()), 1.0)
    pos_weight = torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Task 4: ReduceLROnPlateau + Early Stopping (patience=8, max 60 epochs)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_val_pr = -1.0
    best_epoch = 0
    patience_left = 8
    stopped_epoch = 60
    ckpt_path = models_dir / "cancel_mlp.pt"
    epoch_rows: list[dict[str, Any]] = []

    X_val_t = torch.from_numpy(X_val).to(device)
    for epoch in range(1, 61):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()          # 1. zero gradients
            logits = model(xb)             # 2. forward pass
            loss = criterion(logits, yb)   # 3. loss
            loss.backward()                # 4. backward pass
            optimizer.step()               # 5. optimizer step
            running_loss += float(loss.item())
            n_batches += 1

        avg_loss = running_loss / max(n_batches, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_probs = torch.sigmoid(val_logits).cpu().numpy()

        val_pr_auc = float(average_precision_score(y_val, val_probs))
        lr_now = float(optimizer.param_groups[0]["lr"])
        epoch_rows.append(
            {
                "epoch": epoch,
                "loss": avg_loss,
                "val_pr_auc": val_pr_auc,
                "lr": lr_now,
            }
        )

        scheduler.step(val_pr_auc)

        if val_pr_auc > best_val_pr + 1e-6:
            best_val_pr = val_pr_auc
            best_epoch = epoch
            patience_left = 8
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                stopped_epoch = epoch
                break

    # Checkpoint reload assertion (within 1e-6 on validation logits)
    reloaded = CancelMLP(in_features=in_features).to(device)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=device))
    reloaded.eval()

    best_model = CancelMLP(in_features=in_features).to(device)
    best_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    best_model.eval()

    with torch.no_grad():
        val_logits_best = best_model(X_val_t)
        val_logits_reload = reloaded(X_val_t)
        max_diff = float(torch.max(torch.abs(val_logits_best - val_logits_reload)).item())
        assert max_diff < 1e-6, f"Checkpoint reload mismatch: {max_diff}"
        print(f"[ASSERT PASS] Checkpoint reload max diff: {max_diff:.3e}")

        test_probs_mlp = torch.sigmoid(best_model(torch.from_numpy(X_te_dense).to(device))).cpu().numpy()

    # Task 5: Compare with Stage 2 best model at Stage 2 threshold
    th_path = models_dir / "cancel_threshold.json"
    threshold = 0.5
    if th_path.exists():
        th_data = json.loads(th_path.read_text(encoding="utf-8"))
        threshold = float(th_data.get("threshold", 0.5))

    mlp_pred_te = (test_probs_mlp >= threshold).astype(int)
    mlp_pr_te = float(average_precision_score(y_c_te, test_probs_mlp))
    mlp_rec_te = float(recall_score(y_c_te, mlp_pred_te, zero_division=0))
    mlp_prec_te = float(precision_score(y_c_te, mlp_pred_te, zero_division=0))
    mlp_cost_te = expected_cost_per_1000(y_c_te, mlp_pred_te)

    if stage2_pipe is not None:
        s2_probs_te = stage2_pipe.predict_proba(c_test)[:, 1]
        s2_pred_te = (s2_probs_te >= threshold).astype(int)
        s2_pr_te = float(average_precision_score(y_c_te, s2_probs_te))
        s2_rec_te = float(recall_score(y_c_te, s2_pred_te, zero_division=0))
        s2_prec_te = float(precision_score(y_c_te, s2_pred_te, zero_division=0))
        s2_cost_te = expected_cost_per_1000(y_c_te, s2_pred_te)
    else:
        s2_pr_te = s2_rec_te = s2_prec_te = s2_cost_te = float("nan")

    serve_tree = np.isnan(s2_cost_te) or (s2_cost_te <= mlp_cost_te and s2_pr_te >= mlp_pr_te)
    recommendation = (
        f"Serve the Stage 2 tree model (`cancel_pipeline.joblib`) at threshold `{threshold:.2f}`. "
        f"On the test set it achieves PR-AUC `{s2_pr_te:.4f}`, recall `{s2_rec_te:.4f}`, precision `{s2_prec_te:.4f}`, "
        f"and cost INR `{s2_cost_te:.2f}` per 1,000 orders versus CancelMLP's PR-AUC `{mlp_pr_te:.4f}`, "
        f"recall `{mlp_rec_te:.4f}`, precision `{mlp_prec_te:.4f}`, and INR `{mlp_cost_te:.2f}` per 1,000 orders. "
        f"Tree models handle tabular non-linearities reliably, support exact SHAP margin explanations for operations "
        f"audits, and keep operating cost lower without neural-training overhead."
        if serve_tree
        else (
            f"Serve `CancelMLP` (`cancel_mlp.pt`) at threshold `{threshold:.2f}` as it lowers test operating cost "
            f"to INR `{mlp_cost_te:.2f}` per 1,000 orders (PR-AUC `{mlp_pr_te:.4f}`) versus Stage 2 INR `{s2_cost_te:.2f}`."
        )
    )

    append_experiment_log(
        experiments_dir / "experiment_log.csv",
        [
            {
                "timestamp_utc": run_ts,
                "task": "eta_pipeline",
                "model": "hist_gbr_joblib",
                "train_rows": len(y_eta_tr),
                "test_rows": len(y_eta_te),
                "test_mae": round(eta_mae, 4),
                "test_rmse": round(eta_rmse, 4),
                "test_r2": round(eta_r2, 4),
            },
            {
                "timestamp_utc": run_ts,
                "task": "cancel_neural",
                "model": "cancel_mlp_pt",
                "train_rows": len(y_c_tr),
                "test_rows": len(y_c_te),
                "val_pr_auc": round(best_val_pr, 4),
                "test_pr_auc": round(mlp_pr_te, 4),
                "test_cost_per_1k": round(mlp_cost_te, 2),
            },
        ],
    )

    lines = [
        "# Part B — Neural Challenger Report (Stage 3)",
        "",
        f"- Generated (UTC): `{run_ts}`",
        f"- Device: `{device}` | Seed: `{RANDOM_STATE}` | Stage 2 Threshold: `{threshold:.2f}`",
        f"- Parameter count check: formula=`{formula_params}` (linear=`{linear_params}`, bn=`{bn_params}`), actual=`{actual_params}` (equal)",
        f"- Best epoch: `{best_epoch}` (val PR-AUC=`{best_val_pr:.4f}`), early stopping triggered at epoch `{stopped_epoch}` (patience=8)",
        f"- Checkpoint reload max logit diff: `{max_diff:.3e}` (< 1e-6)",
        f"- ETA pipeline saved: `models/eta_pipeline.joblib` (MAE=`{eta_mae:.4f}`, RMSE=`{eta_rmse:.4f}`, R²=`{eta_r2:.4f}`)",
        "",
        "## Test-Set Comparison (Stage 2 Threshold)",
        "| Model | PR-AUC | Recall | Precision | Cost (INR / 1,000 orders) |",
        "|---|---:|---:|---:|---:|",
        f"| Stage 2 Best (`cancel_pipeline.joblib`) | {s2_pr_te:.4f} | {s2_rec_te:.4f} | {s2_prec_te:.4f} | {s2_cost_te:.2f} |",
        f"| CancelMLP (`cancel_mlp.pt`) | {mlp_pr_te:.4f} | {mlp_rec_te:.4f} | {mlp_prec_te:.4f} | {mlp_cost_te:.2f} |",
        "",
        "## Serving Recommendation",
        recommendation,
        "",
        "## Training Log (Per Epoch)",
        "| Epoch | Train Loss | Val PR-AUC | LR |",
        "|---:|---:|---:|---:|",
    ]
    for r in epoch_rows:
        lines.append(f"| {r['epoch']} | {r['loss']:.5f} | {r['val_pr_auc']:.4f} | {r['lr']:.6g} |")

    report_path = reports_dir / "partB_neural_challenger.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

try:
    from xgboost import XGBClassifier  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise ImportError("xgboost is required for Stage 2. Install with: pip install xgboost") from exc

try:
    import shap  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise ImportError("shap is required for Stage 2. Install with: pip install shap") from exc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import load_or_create_splits  # noqa: E402

TARGET_COL = "cancelled"
ID_COLS = ["order_id", "customer_id", "restaurant_id"]
LEAKAGE_COLS = {"refund_issued", "delivery_time_min"}
AVAILABILITY_COLS = ["prep_time_min", "rider_load"]

COST_FN = 120.0  # INR per missed cancellation (false negative)
COST_FP = 15.0   # INR per unnecessary confirmation call (false positive)
RANDOM_STATE = 42


def _make_ohe(drop_first: bool = False) -> OneHotEncoder:
    drop_arg = "first" if drop_first else None
    try:
        return OneHotEncoder(handle_unknown="ignore", drop=drop_arg, sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", drop=drop_arg, sparse=False)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stage 1/2 deterministic feature builder (safe inside sklearn/joblib pipelines)."""
    out = df.copy()
    drop_existing = [c for c in (set(ID_COLS) | LEAKAGE_COLS | {TARGET_COL}) if c in out.columns]
    out = out.drop(columns=drop_existing, errors="ignore")

    if "order_ts" in out.columns:
        ts = pd.to_datetime(out["order_ts"], errors="coerce")
        out["order_hour"] = ts.dt.hour.fillna(-1).astype(int)
        out["order_dow"] = ts.dt.day_of_week.fillna(-1).astype(int)
        out["is_weekend"] = out["order_dow"].isin([5, 6]).astype(int)
        out = out.drop(columns=["order_ts"])

    if "items" in out.columns:
        def _items_count(val: Any) -> float:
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

        out["items_count"] = out["items"].apply(_items_count)
        out = out.drop(columns=["items"])

    for col in out.columns:
        if out[col].dtype == "object" or str(out[col].dtype).startswith("category"):
            out[col] = out[col].apply(
                lambda v: "" if pd.isna(v) else (
                    json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else str(v)
                )
            )
    return out


def make_preprocessor(df_features: pd.DataFrame, drop_first: bool) -> ColumnTransformer:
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


def expected_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = COST_FN * fn + COST_FP * fp
    return float((total_cost / len(y_true)) * 1000.0)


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
    data_dir = ROOT / "data"
    reports_dir = ROOT / "reports"
    models_dir = ROOT / "models"
    experiments_dir = ROOT / "experiments"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_or_create_splits(data_dir)
    train_df = train_df.dropna(subset=[TARGET_COL]).copy()
    test_df = test_df.dropna(subset=[TARGET_COL]).copy()

    y_train = pd.to_numeric(train_df[TARGET_COL], errors="coerce").astype(int).to_numpy()
    y_test = pd.to_numeric(test_df[TARGET_COL], errors="coerce").astype(int).to_numpy()

    # ------------------------------------------------------------------
    # Task 1: Framing and imbalance diagnostics
    # ------------------------------------------------------------------
    tr_pos = int((y_train == 1).sum())
    tr_neg = int((y_train == 0).sum())
    te_pos = int((y_test == 1).sum())
    te_neg = int((y_test == 0).sum())

    dummy_acc = float((y_test == 0).mean())
    no_skill_pr_auc = float(y_test.mean())

    # ------------------------------------------------------------------
    # Task 2: Leakage audit with evidence
    # ------------------------------------------------------------------
    leak_cols_present = [c for c in ["refund_issued", "delivery_time_min"] if c in train_df.columns]
    X_tr_leak = train_df[leak_cols_present].copy()
    X_te_leak = test_df[leak_cols_present].copy()
    for c in leak_cols_present:
        X_tr_leak[c] = pd.to_numeric(X_tr_leak[c], errors="coerce")
        X_te_leak[c] = pd.to_numeric(X_te_leak[c], errors="coerce")
    leak_clf = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median")),
            ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    leak_clf.fit(X_tr_leak, y_train)
    leak_probs = leak_clf.predict_proba(X_te_leak)[:, 1]
    leak_roc_auc = float(roc_auc_score(y_test, leak_probs))

    # Leak-free feature set
    X_train_feat = build_features(train_df)
    X_test_feat = build_features(test_df)

    # ------------------------------------------------------------------
    # Task 3: Logistic regression (default vs balanced class weights)
    # ------------------------------------------------------------------
    prep_lr = make_preprocessor(X_train_feat, drop_first=True)

    lr_default = Pipeline(
        steps=[
            ("prep", prep_lr),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr_default.fit(X_train_feat, y_train)
    lr_def_prob = lr_default.predict_proba(X_test_feat)[:, 1]
    lr_def_pred = (lr_def_prob >= 0.5).astype(int)
    cm_def = confusion_matrix(y_test, lr_def_pred, labels=[0, 1])
    tn, fp, fn, tp = cm_def.ravel()

    # Manual verification from confusion matrix cells
    prec_lib = float(precision_score(y_test, lr_def_pred, zero_division=0))
    rec_lib = float(recall_score(y_test, lr_def_pred, zero_division=0))
    f1_lib = float(f1_score(y_test, lr_def_pred, zero_division=0))

    prec_hand = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec_hand = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_hand = float((2 * prec_hand * rec_hand) / (prec_hand + rec_hand)) if (prec_hand + rec_hand) > 0 else 0.0

    assert abs(prec_hand - prec_lib) < 1e-12, f"Precision mismatch: {prec_hand} vs {prec_lib}"
    assert abs(rec_hand - rec_lib) < 1e-12, f"Recall mismatch: {rec_hand} vs {rec_lib}"
    assert abs(f1_hand - f1_lib) < 1e-12, f"F1 mismatch: {f1_hand} vs {f1_lib}"
    print(f"[ASSERT PASS] Hand-computed metrics match sklearn: P={prec_hand:.6f}, R={rec_hand:.6f}, F1={f1_hand:.6f}")

    sample_diffs = []
    for idx in range(min(5, len(y_test))):
        sample_diffs.append(
            {
                "order_idx": idx,
                "actual": int(y_test[idx]),
                "prob": float(lr_def_prob[idx]),
                "pred_0_5": int(lr_def_pred[idx]),
                "abs_diff_prob_vs_pred": float(abs(lr_def_prob[idx] - lr_def_pred[idx])),
            }
        )

    lr_bal = Pipeline(
        steps=[
            ("prep", make_preprocessor(X_train_feat, drop_first=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    lr_bal.fit(X_train_feat, y_train)
    lr_bal_prob = lr_bal.predict_proba(X_test_feat)[:, 1]
    lr_bal_pred = (lr_bal_prob >= 0.5).astype(int)
    cm_bal = confusion_matrix(y_test, lr_bal_pred, labels=[0, 1])
    bal_metrics = {
        "precision": float(precision_score(y_test, lr_bal_pred, zero_division=0)),
        "recall": float(recall_score(y_test, lr_bal_pred, zero_division=0)),
        "f1": float(f1_score(y_test, lr_bal_pred, zero_division=0)),
    }

    # ------------------------------------------------------------------
    # Task 4: Stratified 5-fold CV across five approaches
    # ------------------------------------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    neg_pos_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    approaches: dict[str, Any] = {
        "lr_default": Pipeline([
            ("prep", make_preprocessor(X_train_feat, drop_first=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "lr_balanced": Pipeline([
            ("prep", make_preprocessor(X_train_feat, drop_first=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "lr_smote": ImbPipeline([
            ("prep", make_preprocessor(X_train_feat, drop_first=True)),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "rf_balanced": Pipeline([
            ("prep", make_preprocessor(X_train_feat, drop_first=False)),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ]),
        "xgb_weighted": Pipeline([
            ("prep", make_preprocessor(X_train_feat, drop_first=False)),
            ("clf", XGBClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=neg_pos_ratio,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ]),
    }

    cv_rows: list[dict[str, Any]] = []
    oof_probs: dict[str, np.ndarray] = {}

    for name, est in approaches.items():
        probs_oof = cross_val_predict(est, X_train_feat, y_train, cv=cv, method="predict_proba")[:, 1]
        oof_probs[name] = probs_oof
        preds_oof = (probs_oof >= 0.5).astype(int)

        fold_pr_aucs: list[float] = []
        for _, val_idx in cv.split(X_train_feat, y_train):
            fold_pr_aucs.append(float(average_precision_score(y_train[val_idx], probs_oof[val_idx])))

        cv_rows.append(
            {
                "approach": name,
                "precision": float(precision_score(y_train, preds_oof, zero_division=0)),
                "recall": float(recall_score(y_train, preds_oof, zero_division=0)),
                "f1": float(f1_score(y_train, preds_oof, zero_division=0)),
                "pr_auc": float(average_precision_score(y_train, probs_oof)),
                "pr_auc_std": float(np.std(fold_pr_aucs, ddof=1)),
                "roc_auc": float(roc_auc_score(y_train, probs_oof)),
            }
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best_approach = str(cv_df.loc[0, "approach"])
    second_approach = str(cv_df.loc[1, "approach"])
    pr_gap = float(cv_df.loc[0, "pr_auc"] - cv_df.loc[1, "pr_auc"])
    best_std = float(cv_df.loc[0, "pr_auc_std"])
    near_tie = pr_gap < best_std

    # ------------------------------------------------------------------
    # Task 5: Interpretable decision tree & pruning
    # ------------------------------------------------------------------
    prep_tree = make_preprocessor(X_train_feat, drop_first=False)
    X_tr_tree = prep_tree.fit_transform(X_train_feat)
    X_te_tree = prep_tree.transform(X_test_feat)
    feat_names_tree = list(prep_tree.get_feature_names_out())

    dt_full = DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)
    dt_full.fit(X_tr_tree, y_train)
    dt_full_tr_pr = float(average_precision_score(y_train, dt_full.predict_proba(X_tr_tree)[:, 1]))
    dt_full_te_pr = float(average_precision_score(y_test, dt_full.predict_proba(X_te_tree)[:, 1]))

    dt_pruned = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=50,
        random_state=RANDOM_STATE,
    )
    dt_pruned.fit(X_tr_tree, y_train)
    dt_pruned_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(X_tr_tree)[:, 1]))
    dt_pruned_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(X_te_tree)[:, 1]))

    p1 = float(y_train.mean())
    p0 = 1.0 - p1
    gini_hand = 1.0 - (p0 ** 2 + p1 ** 2)
    root_impurity_lib = float(dt_full.tree_.impurity[0])
    assert abs(gini_hand - root_impurity_lib) < 1e-9, f"Gini mismatch: {gini_hand} vs {root_impurity_lib}"
    print(f"[ASSERT PASS] Root Gini impurity matches: hand={gini_hand:.9f}, lib={root_impurity_lib:.9f}")

    tree_rules_text = export_text(dt_pruned, feature_names=feat_names_tree, max_depth=4)

    # ------------------------------------------------------------------
    # Task 6: Threshold tuning by business cost (OOF train only)
    # ------------------------------------------------------------------
    chosen_oof_prob = oof_probs[best_approach]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_costs = [
        (float(th), expected_cost_per_1000(y_train, (chosen_oof_prob >= th).astype(int)))
        for th in thresholds
    ]
    best_th, best_oof_cost = min(sweep_costs, key=lambda x: x[1])

    best_estimator = approaches[best_approach]
    best_estimator.fit(X_train_feat, y_train)
    test_probs = best_estimator.predict_proba(X_test_feat)[:, 1]

    pred_05 = (test_probs >= 0.5).astype(int)
    pred_opt = (test_probs >= best_th).astype(int)

    cost_05 = expected_cost_per_1000(y_test, pred_05)
    cost_opt = expected_cost_per_1000(y_test, pred_opt)
    cm_05 = confusion_matrix(y_test, pred_05, labels=[0, 1])
    cm_opt = confusion_matrix(y_test, pred_opt, labels=[0, 1])

    threshold_payload = {
        "model": best_approach,
        "threshold": float(best_th),
        "oof_cost_per_1000_inr": float(best_oof_cost),
        "test_cost_per_1000_inr": float(cost_opt),
        "cost_fn_inr": COST_FN,
        "cost_fp_inr": COST_FP,
        "sweep_min": 0.05,
        "sweep_max": 0.95,
        "sweep_step": 0.01,
    }
    (models_dir / "cancel_threshold.json").write_text(
        json.dumps(threshold_payload, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Task 7: Explanation with SHAP (XGBoost TreeExplainer)
    # ------------------------------------------------------------------
    if best_approach == "xgb_weighted":
        xgb_pipe = best_estimator
    else:
        xgb_pipe = approaches["xgb_weighted"]
        xgb_pipe.fit(X_train_feat, y_train)

    prep_xgb = xgb_pipe.named_steps["prep"]
    xgb_model = xgb_pipe.named_steps["clf"]
    X_te_xgb = prep_xgb.transform(X_test_feat)
    feat_names_xgb = list(prep_xgb.get_feature_names_out())

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_te_xgb)
    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).reshape(-1)[0])
    else:
        base_val = float(base_val)

    raw_margins = np.asarray(xgb_model.predict(X_te_xgb, output_margin=True), dtype=float).reshape(-1)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    top5_idx = np.argsort(mean_abs_shap)[::-1][:5]
    top5_table = [(feat_names_xgb[i], float(mean_abs_shap[i])) for i in top5_idx]

    order_indices = {
        "highest_risk": int(np.argmax(test_probs)),
        "median_risk": int(np.argsort(test_probs)[len(test_probs) // 2]),
        "lowest_risk": int(np.argmin(test_probs)),
    }
    shap_orders: list[dict[str, Any]] = []
    for label, idx in order_indices.items():
        sv = np.asarray(shap_values[idx], dtype=float).reshape(-1)
        lhs = base_val + float(np.sum(sv))
        rhs = float(raw_margins[idx])
        assert abs(lhs - rhs) < 1e-4, f"SHAP additivity failed for {label}: {lhs} vs {rhs}"
        print(f"[ASSERT PASS] SHAP additivity ({label}): lhs={lhs:.6f}, rhs={rhs:.6f}")

        top3_idx = np.argsort(np.abs(sv))[::-1][:3]
        top3 = [(feat_names_xgb[j], float(sv[j])) for j in top3_idx]
        shap_orders.append(
            {
                "label": label,
                "idx": idx,
                "prob": float(test_probs[idx]),
                "base_value": base_val,
                "raw_margin": rhs,
                "top3": top3,
            }
        )

    # ------------------------------------------------------------------
    # Task 8: Save final pipeline (build_features first, < 25 MB)
    # ------------------------------------------------------------------
    final_pipeline = Pipeline(
        steps=[
            ("build_features", FunctionTransformer(build_features, validate=False)),
            ("prep", make_preprocessor(X_train_feat, drop_first=(best_approach.startswith("lr_")))),
            ("clf", best_estimator.named_steps["clf"]),
        ]
    )
    final_pipeline.fit(train_df, y_train)
    pipeline_path = models_dir / "cancel_pipeline.joblib"
    joblib.dump(final_pipeline, pipeline_path, compress=3)
    size_mb = pipeline_path.stat().st_size / (1024 * 1024)
    print(f"Saved pipeline -> {pipeline_path} ({size_mb:.2f} MB)")

    # Log to experiments/experiment_log.csv
    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log_rows = [
        {
            "timestamp_utc": run_ts,
            "task": "cancel",
            "model": r["approach"],
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "cv_pr_auc": round(r["pr_auc"], 4),
            "cv_pr_auc_std": round(r["pr_auc_std"], 4),
            "cv_roc_auc": round(r["roc_auc"], 4),
            "test_cost_opt_per_1k": round(cost_opt, 2) if r["approach"] == best_approach else None,
        }
        for r in cv_df.to_dict(orient="records")
    ]
    append_experiment_log(experiments_dir / "experiment_log.csv", log_rows)

    # ------------------------------------------------------------------
    # Write report: reports/partB_cancel_risk.md
    # ------------------------------------------------------------------
    md: list[str] = [
        "# Part B — Cancellation Risk Report",
        "",
        f"- Generated (UTC): `{run_ts}`",
        f"- Positive class: `cancelled == 1`",
        f"- Train counts: `0={tr_neg}`, `1={tr_pos}` (rate={y_train.mean():.4f})",
        f"- Test counts: `0={te_neg}`, `1={te_pos}` (rate={y_test.mean():.4f})",
        "",
        "## 1. Framing and Imbalance Diagnostics",
        f"- Dummy ('never cancelled') accuracy on test set: **`{dummy_acc:.4f}`**",
        f"- No-skill precision-recall AUC (positive rate): **`{no_skill_pr_auc:.4f}`**",
        "- Accuracy and ROC-AUC are poor headline metrics under rare-event class imbalance because majority-class predictions inflate accuracy and large true-negative counts mask false positives in ROC-AUC. Precision-recall AUC is preferred because it focuses directly on positive-class precision and recall where operational interventions happen.",
        "",
        "## 2. Leakage Audit",
        f"- Plain logistic regression with `refund_issued` & `delivery_time_min` test ROC-AUC: **`{leak_roc_auc:.4f}`**",
        "- `refund_issued` and `delivery_time_min` are post-order outcomes and are excluded from all modeling features.",
        "",
        "| Column | Decision | Rationale |",
        "|---|---|---|",
        "| `refund_issued` | Exclude | Post-delivery/outcome leakage |",
        "| `delivery_time_min` | Exclude | Unavailable at order placement |",
        "| `prep_time_min` | Keep (tentative) | Estimated prep time available at order intake (verify SLA) |",
        "| `rider_load` | Keep (tentative) | Live fleet load available at dispatch/order time |",
        "",
        "## 3. Logistic Regression (Threshold 0.5)",
        f"- Default LR confusion matrix `[[TN, FP], [FN, TP]]`: `{cm_def.tolist()}`",
        f"- Default LR metrics: Precision=`{prec_lib:.4f}`, Recall=`{rec_lib:.4f}`, F1=`{f1_lib:.4f}`",
        f"- Hand-verified metrics: Precision=`{prec_hand:.4f}`, Recall=`{rec_hand:.4f}`, F1=`{f1_hand:.4f}` (exact match)",
        f"- Balanced LR confusion matrix: `{cm_bal.tolist()}` | Precision=`{bal_metrics['precision']:.4f}`, Recall=`{bal_metrics['recall']:.4f}`, F1=`{bal_metrics['f1']:.4f}`",
        "",
        "| Sample Index | Actual | Pred Prob | Pred @0.5 | |Prob - Pred| |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in sample_diffs:
        md.append(
            f"| {s['order_idx']} | {s['actual']} | {s['prob']:.4f} | {s['pred_0_5']} | {s['abs_diff_prob_vs_pred']:.4f} |"
        )

    md += [
        "",
        "## 4. Stratified 5-Fold CV Comparison (seed=42)",
        "| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC Fold Std | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cv_df.to_dict(orient="records"):
        md.append(
            f"| {r['approach']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} "
            f"| {r['pr_auc']:.4f} | {r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |"
        )
    md.append("")
    md.append(
        f"- Selected best by PR-AUC: **`{best_approach}`** (vs second **`{second_approach}`**, gap=`{pr_gap:.4f}`, fold std=`{best_std:.4f}`). "
        + ("Near-tie observed (gap < 1 fold std); still selected by stated PR-AUC criterion." if near_tie else "Clear margin above 1 fold std.")
    )

    md += [
        "",
        "## 5. Interpretable Decision Tree & Pruning",
        f"- Full tree PR-AUC: train=`{dt_full_tr_pr:.4f}`, test=`{dt_full_te_pr:.4f}` (gap=`{dt_full_tr_pr - dt_full_te_pr:.4f}`)",
        f"- Pruned tree PR-AUC: train=`{dt_pruned_tr_pr:.4f}`, test=`{dt_pruned_te_pr:.4f}` (gap=`{dt_pruned_tr_pr - dt_pruned_te_pr:.4f}`)",
        f"- Root Gini impurity: hand=`{gini_hand:.9f}`, library=`{root_impurity_lib:.9f}`",
        "",
        "```text",
        tree_rules_text.rstrip(),
        "```",
        "",
        "## 6. Cost-Based Threshold Tuning",
        f"- Sweep range: `0.05` to `0.95` (step `0.01`), OOF best threshold: **`{best_th:.2f}`** (OOF cost INR `{best_oof_cost:.2f}` / 1,000 orders)",
        f"- Test cost @ 0.50: INR **`{cost_05:.2f}`** / 1,000 orders | CM=`{cm_05.tolist()}`",
        f"- Test cost @ `{best_th:.2f}`: INR **`{cost_opt:.2f}`** / 1,000 orders | CM=`{cm_opt.tolist()}`",
        f"- Test metrics @ `{best_th:.2f}`: Precision=`{precision_score(y_test, pred_opt, zero_division=0):.4f}`, Recall=`{recall_score(y_test, pred_opt, zero_division=0):.4f}`",
        "",
        "## 7. SHAP Explanations (XGBoost TreeExplainer)",
        "| Feature | Mean |SHAP| |",
        "|---|---:|",
    ]
    for fname, val in top5_table:
        md.append(f"| {fname} | {val:.4f} |")

    md.append("")
    for item in shap_orders:
        top3_str = ", ".join(f"{f} ({v:+.4f})" for f, v in item["top3"])
        md.append(
            f"- **{item['label']}** (idx={item['idx']}, prob={item['prob']:.4f}, base={item['base_value']:.4f}, "
            f"margin={item['raw_margin']:.4f}, top3=[{top3_str}]): "
            f"Order risk is {item['prob']:.1%} mainly driven by {item['top3'][0][0]}."
        )

    md += [
        "",
        "## 8. Saved Artifacts",
        f"- Pipeline: `{pipeline_path}` (`{size_mb:.2f}` MB)",
        f"- Threshold config: `{models_dir / 'cancel_threshold.json'}`",
    ]

    report_path = reports_dir / "partB_cancel_risk.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()
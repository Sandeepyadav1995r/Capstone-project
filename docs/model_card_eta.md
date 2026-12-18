# Model Card - Delivery ETA (eta_pipeline.joblib)

## Overview
- Task: Order-time delivery ETA regression (delivery_time_min).
- Model family: HistGradientBoostingRegressor inside scikit-learn Pipeline starting with build_features.
- Artifact: models/eta_pipeline.joblib
- Reproducibility: random_state=42, repo-root relative paths.

## Intended Use & Scope
- Intended for: Pre-dispatch / order-time ETA estimation for food delivery operations.
- Not intended for: Post-delivery SLA auditing or final billing disputes without raw telemetry verification.

## Data & Leakage Controls
- Uses the Part A train/test split and deterministic leakage-free feature engineering (src/features.py / build_features).
- Excludes post-order / outcome columns (refund_issued, IDs, targets) prior to fitting.

## Evaluation Summary
- Source report: reports/partB_eta_model.md and reports/partB_neural_challenger.md.
- Headline summary:
- Best model (by Test MAE): **`hist_gbr`**
| Model | Train MAE | Train RMSE | Train R2 | Test MAE | Test RMSE | Test R2 |
| hist_gbr | 3.110 | 4.166 | 0.918 | 3.913 | 5.285 | 0.872 |

## Limitations & Risks
- Sensitive to unseen restaurant/item distributions and peak-hour traffic shifts.
- Monitor MAE/RMSE drift and missingness in mlops/monitoring.py and mlops/drift.py.

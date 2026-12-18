# Model Card - Cancellation Risk (cancel_pipeline.joblib)

## Overview
- Task: Order-time rare-event binary classification (cancelled == 1).
- Artifacts: models/cancel_pipeline.joblib, models/cancel_threshold.json (challenger: models/cancel_mlp.pt).
- Operating threshold: 0.11 (tuned on training out-of-fold predictions, never test).

## Business Costs & Framing
- False Negative (missed cancellation): INR 120.0 (wasted rider dispatch).
- False Positive (unnecessary confirmation call): INR 15.0.
- Primary metric: Precision-Recall AUC (due to class imbalance); cost reported in INR per 1,000 orders.

## Data & Leakage Controls
- Audited and excluded post-order leakage columns (refund_issued, delivery_time_min).
- Stratified 5-fold CV (shuffle=True, random_state=42) with imblearn.pipeline.Pipeline so resampling never leaks into validation/test folds.

## Evaluation & Explainability
- Reports: reports/partB_cancel_risk.md and reports/partB_neural_challenger.md.
- Threshold sweep OOF cost (INR / 1,000 orders): 5953.125
- Test cost at tuned threshold (INR / 1,000 orders): 5625.0
- Global & per-order explanations generated via SHAP TreeExplainer (raw margin additivity verified).

## Limitations & Risks
- Rare-event PR-AUC can have non-trivial fold variance; re-check near-ties before promotion.
- Re-calibrate threshold if cancellation base rate or call/dispatch costs change.

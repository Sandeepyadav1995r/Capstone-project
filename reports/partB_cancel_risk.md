# Part B — Cancellation Risk Report

- Generated (UTC): `2026-12-18T21:44:45+00:00`
- Positive class: `cancelled == 1`
- Train counts: `0=8973`, `1=627` (rate=0.0653)
- Test counts: `0=2243`, `1=157` (rate=0.0654)

## 1. Framing and Imbalance Diagnostics
- Dummy ('never cancelled') accuracy on test set: **`0.9346`**
- No-skill precision-recall AUC (positive rate): **`0.0654`**
- Accuracy and ROC-AUC are poor headline metrics under rare-event class imbalance because majority-class predictions inflate accuracy and large true-negative counts mask false positives in ROC-AUC. Precision-recall AUC is preferred because it focuses directly on positive-class precision and recall where operational interventions happen.

## 2. Leakage Audit
- Plain logistic regression with `refund_issued` & `delivery_time_min` test ROC-AUC: **`0.9967`**
- `refund_issued` and `delivery_time_min` are post-order outcomes and are excluded from all modeling features.

| Column | Decision | Rationale |
|---|---|---|
| `refund_issued` | Exclude | Post-delivery/outcome leakage |
| `delivery_time_min` | Exclude | Unavailable at order placement |
| `prep_time_min` | Keep (tentative) | Estimated prep time available at order intake (verify SLA) |
| `rider_load` | Keep (tentative) | Live fleet load available at dispatch/order time |

## 3. Logistic Regression (Threshold 0.5)
- Default LR confusion matrix `[[TN, FP], [FN, TP]]`: `[[2237, 6], [152, 5]]`
- Default LR metrics: Precision=`0.4545`, Recall=`0.0318`, F1=`0.0595`
- Hand-verified metrics: Precision=`0.4545`, Recall=`0.0318`, F1=`0.0595` (exact match)
- Balanced LR confusion matrix: `[[1894, 349], [81, 76]]` | Precision=`0.1788`, Recall=`0.4841`, F1=`0.2612`

| Sample Index | Actual | Pred Prob | Pred @0.5 | |Prob - Pred| |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.1275 | 0 | 0.1275 |
| 1 | 0 | 0.1064 | 0 | 0.1064 |
| 2 | 0 | 0.0984 | 0 | 0.0984 |
| 3 | 0 | 0.0848 | 0 | 0.0848 |
| 4 | 1 | 0.0713 | 0 | 0.0713 |

## 4. Stratified 5-Fold CV Comparison (seed=42)
| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC Fold Std | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| lr_default | 0.5556 | 0.0558 | 0.1014 | 0.2456 | 0.0291 | 0.7612 |
| xgb_weighted | 0.1666 | 0.4864 | 0.2482 | 0.2087 | 0.0334 | 0.7261 |
| lr_balanced | 0.1807 | 0.4561 | 0.2588 | 0.1997 | 0.0267 | 0.7446 |
| rf_balanced | 0.4343 | 0.0686 | 0.1185 | 0.1933 | 0.0165 | 0.7140 |
| lr_smote | 0.1855 | 0.4115 | 0.2557 | 0.1812 | 0.0210 | 0.7357 |

- Selected best by PR-AUC: **`lr_default`** (vs second **`xgb_weighted`**, gap=`0.0369`, fold std=`0.0291`). Clear margin above 1 fold std.

## 5. Interpretable Decision Tree & Pruning
- Full tree PR-AUC: train=`1.0000`, test=`0.0756` (gap=`0.9244`)
- Pruned tree PR-AUC: train=`0.1952`, test=`0.1611` (gap=`0.0342`)
- Root Gini impurity: hand=`0.122093555`, library=`0.122093555`

```text
|--- num__distance_km <= 1.51
|   |--- num__rider_load <= 1.78
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  1.78
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__distance_km <= 0.11
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  0.11
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|--- num__distance_km >  1.51
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_hour <= 0.84
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_hour >  0.84
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_rain <= 0.50
|   |   |   |--- num__order_hour <= -0.14
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_hour >  -0.14
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_rain >  0.50
|   |   |   |--- class: 0
```

## 6. Cost-Based Threshold Tuning
- Sweep range: `0.05` to `0.95` (step `0.01`), OOF best threshold: **`0.11`** (OOF cost INR `5953.12` / 1,000 orders)
- Test cost @ 0.50: INR **`7637.50`** / 1,000 orders | CM=`[[2237, 6], [152, 5]]`
- Test cost @ `0.11`: INR **`5625.00`** / 1,000 orders | CM=`[[1959, 284], [77, 80]]`
- Test metrics @ `0.11`: Precision=`0.2198`, Recall=`0.5096`

## 7. SHAP Explanations (XGBoost TreeExplainer)
| Feature | Mean |SHAP| |
|---|---:|
| num__distance_km | 0.5166 |
| num__rider_load | 0.4850 |
| cat__payment_mode_cod | 0.3803 |
| num__promo_used | 0.2535 |
| cat__weather_heavy_rain | 0.1388 |

- **highest_risk** (idx=1189, prob=0.7969, base=0.1283, margin=2.8326, top3=[num__distance_km (+1.3206), num__rider_load (+0.8599), cat__order_value_inr_1387.0 (+0.7013)]): Order risk is 79.7% mainly driven by num__distance_km.
- **median_risk** (idx=1396, prob=0.0355, base=0.1283, margin=-1.3140, top3=[cat__payment_mode_cod (+0.6141), num__rider_load (-0.5567), num__promo_used (-0.4237)]): Order risk is 3.6% mainly driven by cat__payment_mode_cod.
- **lowest_risk** (idx=1311, prob=0.0018, base=0.1283, margin=-4.1340, top3=[num__rider_load (-1.0561), cat__city_DELHI (-0.9713), num__distance_km (-0.8423)]): Order risk is 0.2% mainly driven by num__rider_load.

## 8. Saved Artifacts
- Pipeline: `D:\capstone project\Capstone-project\models\cancel_pipeline.joblib` (`0.03` MB)
- Threshold config: `D:\capstone project\Capstone-project\models\cancel_threshold.json`

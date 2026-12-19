# Part C — Customer Intelligence Report

## 1. Customer Segmentation (K-Means & Dunn Index)

Features standardised with `StandardScaler`: `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`. K-Means run with `n_init=10` and `random_state=42` for K = 2 to 7.

| K | WCSS (Inertia) | Dunn Index |
| :---: | :---: | :---: |
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

**Chosen K = 3.** Reading the elbow curve shows diminishing returns in WCSS reduction beyond K = 3, while the Dunn index supports K = 3 as a strong balance between compact intra-cluster diameter and inter-cluster separation.

## 2. Segment Profiles & PCA Dimensionality Reduction

### Segment Profiles (Unscaled Means)

| Segment | Business Name | Size | `monthly_orders` | `avg_order_value_inr` | `promo_share` | `late_night_share` | Recommended Action |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | Late-Night Regulars | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Run late-night bundle combos (10 PM–2 AM) and pre-position riders in dense zones. |
| 1 | Low-Frequency Casuals | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Trigger personalized win-back nudges featuring top-rated nearby restaurants. |
| 2 | High-Value Loyalists | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Offer VIP priority delivery and early access to partner restaurant launches. |

### PCA Explained Variance Ratio

| Component | Explained Variance Ratio | Cumulative Variance |
| :---: | :---: | :---: |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- Sum of explained-variance ratios: **1.00000000** (within `1e-6` of 1.0).
- Components needed to retain ≥95% variance: **3**.

### 2D PCA Coordinates of Cluster Centroids

| Segment | Business Name | PC1 | PC2 |
| :---: | :--- | :---: | :---: |
| 0 | Late-Night Regulars | 1.4340 | 2.2305 |
| 1 | Low-Frequency Casuals | -1.5106 | 0.0398 |
| 2 | High-Value Loyalists | 1.2697 | -1.2700 |

**PCA Limitation:** PCA captures only linear combinations of the four standardised behavioural features, so it can blur non-linear or skewed cluster boundaries in two dimensions. It also discards minor-component variance when projected onto PC1–PC2, meaning segment separation that relies on the remaining components is not fully visible in the 2D table.

## 3. Anomaly Detection — Three Methods

Evaluated on cleaned train + test orders combined (numeric missing values imputed with the median) against `data/anomaly_truth.csv`.

| Method | Flagged | True Positives | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Z-score (|z| > 3 on order_value_inr) | 106 | 106 | 1.0000 | 0.8833 | 0.9381 |
| IQR rule (1.5x IQR on order_value_inr) | 205 | 106 | 0.5171 | 0.8833 | 0.6523 |
| Isolation Forest (contamination=0.01, 5 features) | 120 | 106 | 0.8833 | 0.8833 | 0.8833 |

## 4. Sensitivity Analysis & Deployment Decision

### Isolation Forest Contamination Sweep

| Contamination | Flagged | True Positives | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 106 | 0.8833 | 0.8833 | 0.8833 |
| 0.02 | 240 | 108 | 0.4500 | 0.9000 | 0.6000 |

### Deployment Choice & Z-Score Limits

In the Task 3 table, the z-score rule on order_value_inr actually achieves the highest F1 (0.9381, Precision 1.0000, Recall 0.8833), ahead of Isolation Forest at contamination=0.01 (F1 0.8833). Even so, I would deploy Isolation Forest (contamination=0.01) in production because it evaluates all five basket features together and catches multivariate anomalies that a single-column spend rule misses. A z-score rule fails under strong positive skew and masking of the mean and standard deviation by extreme values; both conditions are present here (skewed order_value_inr with extreme injected baskets), though the injected baskets are separated enough that z-score still has zero false positives.
## 5. Item-Based Collaborative Filtering

- **Dataset:** 2996 users × 80 restaurants, 19694 observed ratings.
- **Matrix sparsity:** **91.7832%**.
- **Neighbour rule:** For user *u* and restaurant *i*, keep restaurants rated by *u* in the training set with strictly positive item-item cosine similarity to *i* (computed on mean-centred columns with unrated = 0), take up to the **top 10** highest-similarity neighbours (ties broken by smaller `restaurant_id`), and predict `u_mean + sum(sim * centered_rating) / sum(|sim|)`. Fallback to `u_mean` if no positive neighbour exists, or the global training mean if *u* has no training ratings.

### Test-Set RMSE (20% Hold-out, seed 42)

| Predictor | Test RMSE |
| :--- | :---: |
| Global-mean predictor | 1.1751 |
| Item-based CF (top-10 positive cosine) | 1.0055 |

The **item-based CF predictor achieves a lower RMSE (1.0055 vs 1.1751)** because user mean-centring plus local item-item similarities capture user taste preferences rather than predicting a single constant. At **91.78% sparsity**, the modest improvement reflects limited overlapping co-ratings between restaurant pairs.

### Top-5 Recommendations (Refit on All Ratings, Excluding Already-Rated)

#### User 1

| Rank | `restaurant_id` | Predicted Rating |
| :---: | :---: | :---: |
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

#### User 2

| Rank | `restaurant_id` | Predicted Rating |
| :---: | :---: | :---: |
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

#### User 3

| Rank | `restaurant_id` | Predicted Rating |
| :---: | :---: | :---: |
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

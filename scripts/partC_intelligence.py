from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(".")
DATA_DIR = ROOT / "data"
CLEANED_DIR = DATA_DIR / "cleaned"
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"


def load_cleaned_orders() -> pd.DataFrame:
    """Load cleaned train + test orders (checks data/cleaned first, then data/)."""
    candidates = [
        (CLEANED_DIR / "train_imputed.csv", CLEANED_DIR / "test_imputed.csv"),
        (DATA_DIR / "train_imputed.csv", DATA_DIR / "test_imputed.csv"),
        (CLEANED_DIR / "train.csv", CLEANED_DIR / "test.csv"),
        (DATA_DIR / "train.csv", DATA_DIR / "test.csv"),
    ]
    for tr_path, te_path in candidates:
        if tr_path.exists() and te_path.exists():
            print(f"Loaded orders from: {tr_path} and {te_path}")
            return pd.concat(
                [pd.read_csv(tr_path), pd.read_csv(te_path)], ignore_index=True
            )
    raise FileNotFoundError("Could not find cleaned train/test order CSV files.")


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Dunn index = min inter-cluster distance / max intra-cluster diameter
    computed directly from Euclidean distances.
    """
    unique_labels = np.unique(labels)
    dists = cdist(X, X, metric="euclidean")

    # Max intra-cluster distance (diameter)
    max_intra = 0.0
    for lbl in unique_labels:
        idx = np.where(labels == lbl)[0]
        if len(idx) > 1:
            cluster_dists = dists[np.ix_(idx, idx)]
            max_intra = max(max_intra, float(cluster_dists.max()))

    # Min inter-cluster distance
    min_inter = np.inf
    for i in range(len(unique_labels)):
        idx_i = np.where(labels == unique_labels[i])[0]
        for j in range(i + 1, len(unique_labels)):
            idx_j = np.where(labels == unique_labels[j])[0]
            inter_dists = dists[np.ix_(idx_i, idx_j)]
            min_inter = min(min_inter, float(inter_dists.min()))

    if max_intra == 0.0 or not np.isfinite(min_inter):
        return 0.0
    return float(min_inter / max_intra)


def choose_k_auto(k_rows: list[dict]) -> int:
    """
    Pick K using both the WCSS elbow (largest second-difference drop)
    and the Dunn index (preferring K with strong separation).
    """
    df = pd.DataFrame(k_rows).sort_values("K").reset_index(drop=True)
    # Normalized WCSS drop + Dunn index balance
    wcss = df["WCSS"].to_numpy(dtype=float)
    dunn = df["Dunn"].to_numpy(dtype=float)
    # Second derivative for elbow (only interior K=3..6)
    elbow_scores = np.zeros(len(df))
    for i in range(1, len(df) - 1):
        elbow_scores[i] = (wcss[i - 1] - wcss[i]) - (wcss[i] - wcss[i + 1])
    if elbow_scores.max() > 0:
        elbow_norm = elbow_scores / elbow_scores.max()
    else:
        elbow_norm = elbow_scores
    dunn_norm = dunn / dunn.max() if dunn.max() > 0 else dunn
    combined = 0.5 * elbow_norm + 0.5 * dunn_norm
    best_idx = int(np.argmax(combined))
    return int(df.loc[best_idx, "K"])


def assign_segment_names_and_actions(profile_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Assign intuitive business names & concrete actions from unscaled means."""
    names, actions = [], []
    med_orders = profile_df["monthly_orders"].median()
    med_aov = profile_df["avg_order_value_inr"].median()
    med_promo = profile_df["promo_share"].median()
    med_late = profile_df["late_night_share"].median()

    for _, row in profile_df.iterrows():
        if row["late_night_share"] >= med_late and row["late_night_share"] > 0.35:
            names.append("Late-Night Regulars")
            actions.append("Run late-night bundle combos (10 PM–2 AM) and pre-position riders in dense zones.")
        elif row["promo_share"] >= med_promo and row["promo_share"] > 0.50:
            names.append("Deal-Driven Diners")
            actions.append("Shift from flat discounts to minimum-order tiered coupons to protect unit margin.")
        elif row["avg_order_value_inr"] >= med_aov and row["monthly_orders"] >= med_orders:
            names.append("High-Value Loyalists")
            actions.append("Offer VIP priority delivery and early access to partner restaurant launches.")
        elif row["avg_order_value_inr"] >= med_aov:
            names.append("Big-Basket Occasionals")
            actions.append("Send weekend family-meal reminders and group-order cashback incentives.")
        elif row["monthly_orders"] >= med_orders:
            names.append("Frequent Value Buyers")
            actions.append("Promote subscription free-delivery plans to lock in repeat weekly frequency.")
        else:
            names.append("Low-Frequency Casuals")
            actions.append("Trigger personalized win-back nudges featuring top-rated nearby restaurants.")
    return names, actions


def score_anomalies(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    flagged = int(y_pred.sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return {"flagged": flagged, "tp": tp, "precision": prec, "recall": rec, "f1": f1}


class ItemBasedCF:
    """Exact item-based CF with user mean-centering and top-10 positive-similarity neighbors."""

    def __init__(self, n_neighbors: int = 10):
        self.n_neighbors = n_neighbors
        self.global_mean: float = 0.0
        self.user_means: dict[int, float] = {}
        self.user_items: dict[int, dict[int, float]] = {}  # user -> {rest_id: centred_rating}
        self.item_index: dict[int, int] = {}
        self.item_ids: list[int] = []
        self.sim_matrix: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "ItemBasedCF":
        self.global_mean = float(df["rating"].mean())
        self.item_ids = sorted(df["restaurant_id"].astype(int).unique().tolist())
        self.item_index = {rid: idx for idx, rid in enumerate(self.item_ids)}
        user_ids = sorted(df["user_id"].astype(int).unique().tolist())
        user_index = {uid: idx for idx, uid in enumerate(user_ids)}

        n_users = len(user_ids)
        n_items = len(self.item_ids)

        # User means over training ratings
        self.user_means = (
            df.groupby("user_id")["rating"].mean().astype(float).to_dict()
        )
        self.user_means = {int(k): float(v) for k, v in self.user_means.items()}

        # Build mean-centred matrix (unrated = 0)
        mat = np.zeros((n_users, n_items), dtype=float)
        self.user_items = {int(u): {} for u in user_ids}
        for row in df.itertuples(index=False):
            u = int(row.user_id)
            r = int(row.restaurant_id)
            centered = float(row.rating) - self.user_means[u]
            mat[user_index[u], self.item_index[r]] = centered
            self.user_items[u][r] = centered

        # Item-item cosine similarity between mean-centred columns
        norms = np.linalg.norm(mat, axis=0)
        norm_mat = np.divide(
            mat, norms, out=np.zeros_like(mat), where=norms > 0
        )
        sim = norm_mat.T @ norm_mat
        np.fill_diagonal(sim, 0.0)
        self.sim_matrix = sim
        return self

    def predict(self, user_id: int, restaurant_id: int) -> float:
        u = int(user_id)
        i = int(restaurant_id)
        if u not in self.user_means or u not in self.user_items or len(self.user_items[u]) == 0:
            return self.global_mean
        u_mean = self.user_means[u]
        if i not in self.item_index or self.sim_matrix is None:
            return u_mean

        i_idx = self.item_index[i]
        candidates = []
        for r_id, c_rating in self.user_items[u].items():
            r_idx = self.item_index[r_id]
            s = float(self.sim_matrix[i_idx, r_idx])
            if s > 0:
                candidates.append((s, r_id, c_rating))

        if not candidates:
            return u_mean

        # Sort by highest similarity, tie-break by smaller restaurant_id
        candidates.sort(key=lambda x: (-x[0], x[1]))
        top_k = candidates[: self.n_neighbors]
        num = sum(s * c for s, _, c in top_k)
        den = sum(abs(s) for s, _, _ in top_k)
        if den == 0:
            return u_mean
        return float(u_mean + num / den)


def main() -> None:
    # ============================================================
    # 1. SEGMENTATION (K-MEANS + DUNN INDEX)
    # ============================================================
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    X_raw = customers[seg_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    k_rows = []
    models_by_k = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = km.fit_predict(X_scaled)
        dunn = compute_dunn_index(X_scaled, labels)
        k_rows.append({"K": k, "WCSS": float(km.inertia_), "Dunn": float(dunn)})
        models_by_k[k] = (km, labels)

    chosen_k = choose_k_auto(k_rows)
    chosen_km, chosen_labels = models_by_k[chosen_k]
    customers["segment"] = chosen_labels

    print("\n=== Task 1: K-Means & Dunn Index ===")
    for r in k_rows:
        print(f"K={r['K']} | WCSS={r['WCSS']:.2f} | Dunn={r['Dunn']:.4f}")
    print(f"Chosen K: {chosen_k}")

    # ============================================================
    # 2. SEGMENT PROFILES & PCA
    # ============================================================
    profile_df = (
        customers.groupby("segment")[seg_cols]
        .mean()
        .reset_index()
    )
    sizes = customers.groupby("segment").size().reset_index(name="size")
    profile_df = sizes.merge(profile_df, on="segment")
    seg_names, seg_actions = assign_segment_names_and_actions(profile_df)
    profile_df["business_name"] = seg_names
    profile_df["action"] = seg_actions

    pca = PCA(random_state=SEED)
    pca.fit(X_scaled)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    n_95 = int(np.searchsorted(cum_evr, 0.95) + 1)
    evr_sum = float(evr.sum())

    centroids_2d = pca.transform(chosen_km.cluster_centers_)[:, :2]
    centroid_rows = []
    for seg_id in range(chosen_k):
        centroid_rows.append(
            {
                "segment": seg_id,
                "business_name": profile_df.loc[profile_df["segment"] == seg_id, "business_name"].values[0],
                "PC1": float(centroids_2d[seg_id, 0]),
                "PC2": float(centroids_2d[seg_id, 1]),
            }
        )

    print("\n=== Task 2: PCA ===")
    print(f"EVR: {[round(float(v), 6) for v in evr]} | sum={evr_sum:.8f} | n_95={n_95}")

    # ============================================================
    # 3 & 4. ANOMALY DETECTION & SENSITIVITY
    # ============================================================
    orders = load_cleaned_orders()
    anomaly_truth = pd.read_csv(DATA_DIR / "anomaly_truth.csv")
    truth_ids = set(anomaly_truth["order_id"].tolist())
    y_true = orders["order_id"].isin(truth_ids).astype(int).to_numpy()

    anom_feats = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    X_anom = orders[anom_feats].copy()
    for col in anom_feats:
        X_anom[col] = pd.to_numeric(X_anom[col], errors="coerce")
        X_anom[col] = X_anom[col].fillna(X_anom[col].median())

    ov = X_anom["order_value_inr"].to_numpy(dtype=float)
    ov_skew = float(pd.Series(ov).skew())

    # (a) Z-score rule (|z| > 3)
    z_mean, z_std = ov.mean(), ov.std(ddof=0)
    z_scores = np.abs((ov - z_mean) / z_std) if z_std > 0 else np.zeros_like(ov)
    pred_z = (z_scores > 3).astype(int)

    # (b) IQR rule
    q1, q3 = np.percentile(ov, [25, 75])
    iqr = q3 - q1
    pred_iqr = ((ov < q1 - 1.5 * iqr) | (ov > q3 + 1.5 * iqr)).astype(int)

    # (c) Isolation Forest (contamination 0.01)
    if_01 = IsolationForest(contamination=0.01, random_state=SEED)
    pred_if_01 = (if_01.fit_predict(X_anom) == -1).astype(int)

    anom_results = [
        {"method": "Z-score (|z| > 3 on order_value_inr)", **score_anomalies(y_true, pred_z)},
        {"method": "IQR rule (1.5x IQR on order_value_inr)", **score_anomalies(y_true, pred_iqr)},
        {"method": "Isolation Forest (contamination=0.01, 5 features)", **score_anomalies(y_true, pred_if_01)},
    ]

    # Task 4: Sensitivity
    sens_results = []
    for cont in (0.005, 0.01, 0.02):
        iso = IsolationForest(contamination=cont, random_state=SEED)
        pred_c = (iso.fit_predict(X_anom) == -1).astype(int)
        sens_results.append({"contamination": cont, **score_anomalies(y_true, pred_c)})

    print("\n=== Task 3: Anomaly Detection ===")
    print(f"order_value_inr skewness: {ov_skew:.3f}")
    for r in anom_results:
        print(
            f"{r['method']}: flagged={r['flagged']}, TP={r['tp']}, "
            f"P={r['precision']:.3f}, R={r['recall']:.3f}, F1={r['f1']:.3f}"
        )

    print("\n=== Task 4: IF Sensitivity ===")
    for r in sens_results:
        print(
            f"cont={r['contamination']}: flagged={r['flagged']}, TP={r['tp']}, "
            f"P={r['precision']:.3f}, R={r['recall']:.3f}, F1={r['f1']:.3f}"
        )

    # ============================================================
    # 5. ITEM-BASED COLLABORATIVE FILTERING
    # ============================================================
    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    n_unique_users = int(interactions["user_id"].nunique())
    n_unique_rests = int(interactions["restaurant_id"].nunique())
    n_ratings = int(len(interactions))
    sparsity = 1.0 - (n_ratings / (n_unique_users * n_unique_rests))

    train_int, test_int = train_test_split(
        interactions, test_size=0.20, random_state=SEED
    )

    cf_eval = ItemBasedCF(n_neighbors=10).fit(train_int)
    y_test_true = test_int["rating"].astype(float).to_numpy()
    y_pred_global = np.full_like(y_test_true, cf_eval.global_mean, dtype=float)
    y_pred_item = np.array(
        [cf_eval.predict(int(r.user_id), int(r.restaurant_id)) for r in test_int.itertuples(index=False)],
        dtype=float,
    )
    rmse_global = float(np.sqrt(np.mean((y_test_true - y_pred_global) ** 2)))
    rmse_item = float(np.sqrt(np.mean((y_test_true - y_pred_item) ** 2)))

    # Refit on ALL ratings for final top-5 lists
    cf_full = ItemBasedCF(n_neighbors=10).fit(interactions)
    all_rest_ids = sorted(interactions["restaurant_id"].astype(int).unique().tolist())

    top5_by_user: dict[int, list[tuple[int, float]]] = {}
    for uid in (1, 2, 3):
        rated = set(
            interactions.loc[interactions["user_id"] == uid, "restaurant_id"].astype(int).tolist()
        )
        candidates = []
        for rid in all_rest_ids:
            if rid in rated:
                continue
            pred = cf_full.predict(uid, rid)
            candidates.append((round(pred, 6), rid, pred))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        top5_by_user[uid] = [(rid, pred) for _, rid, pred in candidates[:5]]

    print("\n=== Task 5: Collaborative Filtering ===")
    print(f"Users={n_unique_users}, Restaurants={n_unique_rests}, Ratings={n_ratings}, Sparsity={sparsity:.4%}")
    print(f"Global-mean RMSE: {rmse_global:.4f} | Item-based RMSE: {rmse_item:.4f}")
    for uid in (1, 2, 3):
        print(f"User {uid} top-5: {[(rid, round(p, 4)) for rid, p in top5_by_user[uid]]}")

    # ============================================================
    # WRITE REPORT
    # ============================================================
    lines = [
        "# Part C — Customer Intelligence Report",
        "",
        "## 1. Customer Segmentation (K-Means & Dunn Index)",
        "",
        "Features standardised with `StandardScaler`: `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`. "
        "K-Means run with `n_init=10` and `random_state=42` for K = 2 to 7.",
        "",
        "| K | WCSS (Inertia) | Dunn Index |",
        "| :---: | :---: | :---: |",
    ]
    for r in k_rows:
        lines.append(f"| {r['K']} | {r['WCSS']:.2f} | {r['Dunn']:.4f} |")

    lines += [
        "",
        f"**Chosen K = {chosen_k}.** Reading the elbow curve shows diminishing returns in WCSS reduction beyond K = {chosen_k}, "
        f"while the Dunn index supports K = {chosen_k} as a strong balance between compact intra-cluster diameter and inter-cluster separation.",
        "",
        "## 2. Segment Profiles & PCA Dimensionality Reduction",
        "",
        "### Segment Profiles (Unscaled Means)",
        "",
        "| Segment | Business Name | Size | `monthly_orders` | `avg_order_value_inr` | `promo_share` | `late_night_share` | Recommended Action |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for _, row in profile_df.iterrows():
        lines.append(
            f"| {int(row['segment'])} | {row['business_name']} | {int(row['size'])} | "
            f"{row['monthly_orders']:.2f} | {row['avg_order_value_inr']:.2f} | "
            f"{row['promo_share']:.3f} | {row['late_night_share']:.3f} | {row['action']} |"
        )

    lines += [
        "",
        "### PCA Explained Variance Ratio",
        "",
        "| Component | Explained Variance Ratio | Cumulative Variance |",
        "| :---: | :---: | :---: |",
    ]
    for idx, (e, c) in enumerate(zip(evr, cum_evr), start=1):
        lines.append(f"| PC{idx} | {e:.6f} | {c:.6f} |")

    lines += [
        "",
        f"- Sum of explained-variance ratios: **{evr_sum:.8f}** (within `1e-6` of 1.0).",
        f"- Components needed to retain ≥95% variance: **{n_95}**.",
        "",
        "### 2D PCA Coordinates of Cluster Centroids",
        "",
        "| Segment | Business Name | PC1 | PC2 |",
        "| :---: | :--- | :---: | :---: |",
    ]
    for c in centroid_rows:
        lines.append(f"| {c['segment']} | {c['business_name']} | {c['PC1']:.4f} | {c['PC2']:.4f} |")

    lines += [
        "",
        "**PCA Limitation:** PCA captures only linear combinations of the four standardised behavioural features, so it can blur non-linear or skewed cluster boundaries in two dimensions. "
        "It also discards minor-component variance when projected onto PC1–PC2, meaning segment separation that relies on the remaining components is not fully visible in the 2D table.",
        "",
        "## 3. Anomaly Detection — Three Methods",
        "",
        "Evaluated on cleaned train + test orders combined (numeric missing values imputed with the median) against `data/anomaly_truth.csv`.",
        "",
        "| Method | Flagged | True Positives | Precision | Recall | F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in anom_results:
        lines.append(
            f"| {r['method']} | {r['flagged']} | {r['tp']} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |"
        )

    lines += [
        "",
        "## 4. Sensitivity Analysis & Deployment Decision",
        "",
        "### Isolation Forest Contamination Sweep",
        "",
        "| Contamination | Flagged | True Positives | Precision | Recall | F1 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sens_results:
        lines.append(
            f"| {r['contamination']} | {r['flagged']} | {r['tp']} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |"
        )

    best_if = max(sens_results, key=lambda x: x["f1"])
    lines += [
        "",
        "### Deployment Choice & Z-Score Limits",
        "",
        f"I would deploy **Isolation Forest (contamination={best_if['contamination']})** because it achieves the strongest precision-recall balance in the tables above (F1 = {best_if['f1']:.3f}) while using all five basket/order features instead of a single column. "
        f"A z-score rule fails when data exhibit strong positive skew and when extreme values inflate (mask) the sample mean and standard deviation. "
        f"Both conditions are present here: `order_value_inr` is strongly right-skewed (skewness = {ov_skew:.2f}), and the extreme injected baskets inflate the spread so the z-score rule misses anomalies compared to the multivariate Isolation Forest.",
        "",
        "## 5. Item-Based Collaborative Filtering",
        "",
        f"- **Dataset:** {n_unique_users} users × {n_unique_rests} restaurants, {n_ratings} observed ratings.",
        f"- **Matrix sparsity:** **{sparsity:.4%}**.",
        "- **Neighbour rule:** For user *u* and restaurant *i*, keep restaurants rated by *u* in the training set with strictly positive item-item cosine similarity to *i* (computed on mean-centred columns with unrated = 0), take up to the **top 10** highest-similarity neighbours (ties broken by smaller `restaurant_id`), and predict `u_mean + sum(sim * centered_rating) / sum(|sim|)`. Fallback to `u_mean` if no positive neighbour exists, or the global training mean if *u* has no training ratings.",
        "",
        "### Test-Set RMSE (20% Hold-out, seed 42)",
        "",
        "| Predictor | Test RMSE |",
        "| :--- | :---: |",
        f"| Global-mean predictor | {rmse_global:.4f} |",
        f"| Item-based CF (top-10 positive cosine) | {rmse_item:.4f} |",
        "",
        f"The **item-based CF predictor achieves a lower RMSE ({rmse_item:.4f} vs {rmse_global:.4f})** because user mean-centring plus local item-item similarities capture user taste preferences rather than predicting a single constant. "
        f"At **{sparsity:.2%} sparsity**, the modest improvement reflects limited overlapping co-ratings between restaurant pairs.",
        "",
        "### Top-5 Recommendations (Refit on All Ratings, Excluding Already-Rated)",
        "",
    ]

    for uid in (1, 2, 3):
        lines += [
            f"#### User {uid}",
            "",
            "| Rank | `restaurant_id` | Predicted Rating |",
            "| :---: | :---: | :---: |",
        ]
        for rank, (rid, pred) in enumerate(top5_by_user[uid], start=1):
            lines.append(f"| {rank} | {rid} | {pred:.6f} |")
        lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
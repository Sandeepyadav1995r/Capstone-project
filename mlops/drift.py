from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
LEAKAGE_EXCLUDED = {"prep_time_min", "rider_load"}
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]


def _psi_from_shares(expected: np.ndarray, actual: np.ndarray) -> float:
    eps = 1e-4
    exp = np.clip(expected, eps, None)
    act = np.clip(actual, eps, None)
    exp = exp / exp.sum()
    act = act / act.sum()
    return float(np.sum((act - exp) * np.log(act / exp)))


def flag_psi(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def _to_float_array(series: pd.Series) -> np.ndarray:
    s = series.dropna()
    if s.dtype == object or str(s.dtype).startswith("string"):
        s = s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)

def compute_numeric_drift(ref: pd.Series, cur: pd.Series, n_quantiles: int = 10) -> dict:
    r = _to_float_array(ref)
    c = _to_float_array(cur)
    ks_stat, ks_p = ks_2samp(r, c)

    edges = np.unique(np.quantile(r, np.linspace(0.0, 1.0, n_quantiles + 1)))
    n_bins = max(1, len(edges) - 1)
    if n_bins == 1:
        psi = 0.0
    else:
        r_counts, _ = np.histogram(r, bins=edges)
        c_counts, _ = np.histogram(c, bins=edges)
        r_shares = np.where(r_counts == 0, 1e-4, r_counts / max(len(r), 1))
        c_shares = np.where(c_counts == 0, 1e-4, c_counts / max(len(c), 1))
        psi = _psi_from_shares(r_shares, c_shares)

    return {
        "bins_used": n_bins,
        "ks_stat": float(ks_stat),
        "ks_p": float(ks_p),
        "psi": float(psi),
        "flag": flag_psi(psi),
    }


def compute_weather_psi(ref_weather: pd.Series, cur_weather: pd.Series) -> dict:
    r_cat = ref_weather.fillna("missing").astype(str)
    c_cat = cur_weather.fillna("missing").astype(str)
    r_shares = np.array([(r_cat == k).mean() for k in WEATHER_CATS], dtype=float)
    c_shares = np.array([(c_cat == k).mean() for k in WEATHER_CATS], dtype=float)
    psi = _psi_from_shares(r_shares, c_shares)
    return {"bins_used": len(WEATHER_CATS), "psi": psi, "flag": flag_psi(psi)}


def make_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    target_heavy = int(round(0.25 * len(shifted)))
    weather_norm = shifted["weather"].fillna("missing").astype(str)
    current_heavy_idx = shifted.index[weather_norm == "heavy_rain"].tolist()
    candidates = shifted.index[weather_norm != "heavy_rain"].tolist()

    needed = max(0, target_heavy - len(current_heavy_idx))
    if needed > 0 and candidates:
        chosen = rng.choice(candidates, size=min(needed, len(candidates)), replace=False)
        shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted


def build_drift_report(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    shifted_df = make_shifted_test(test_df, seed=42)
    tables: dict[str, pd.DataFrame] = {}
    for label, cur_df in [("unshifted_test", test_df), ("shifted_test", shifted_df)]:
        rows = []
        for col in NUMERIC_INPUTS:
            res = compute_numeric_drift(train_df[col], cur_df[col])
            rows.append(
                {
                    "feature": col,
                    "role": "not a model feature" if col in LEAKAGE_EXCLUDED else "model input",
                    **res,
                }
            )
        w = compute_weather_psi(train_df["weather"], cur_df["weather"])
        rows.append({"feature": "weather", "role": "model input", "ks_stat": np.nan, "ks_p": np.nan, **w})
        tables[label] = pd.DataFrame(rows)
    return tables

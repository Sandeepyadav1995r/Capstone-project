from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import sys
import __main__
from src.features import build_features as _build_features_shim
setattr(__main__, "build_features", _build_features_shim)
setattr(sys.modules.get("__main__", __main__), "build_features", _build_features_shim)

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mlops.monitoring import MetricsRegistry

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
PRED_LOG = LOGS_DIR / "predictions.jsonl"

app = FastAPI(title="Capstone Delivery API", version="1.0.0")
metrics = MetricsRegistry()

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s+prompt",
    r"reveal\s+.*(secret|key|password|token)",
    r"developer\s+message",
    r"jailbreak",
]


class PredictRequest(BaseModel):
    restaurant_id: str | int = Field(...)
    city: str = Field(..., min_length=1)
    items: float = Field(..., gt=0)
    order_value_inr: float = Field(..., ge=0)
    distance_km: float = Field(..., gt=0)
    weather: str = Field(..., min_length=1)
    prep_time_min: float = Field(..., ge=0)
    rider_load: float = Field(..., ge=0)
    promo_used: int = Field(0, ge=0, le=1)


class SupportAskRequest(BaseModel):
    question: str | None = None
    query: str | None = None


def _load_joblib(name: str) -> Any:
    path = MODELS_DIR / name
    if path.exists():
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None


ETA_MODEL = _load_joblib("eta_pipeline.joblib")
CANCEL_MODEL = _load_joblib("cancel_pipeline.joblib")


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return float(val) if np.isfinite(val) else default
    cleaned = re.sub(r"[^0-9.\-]", "", str(val))
    try:
        out = float(cleaned)
        return out if np.isfinite(out) else default
    except ValueError:
        return default


def _log_prediction(endpoint: str, payload: dict[str, Any], result: dict[str, Any], latency_ms: float, cancel_flag: int | None = None) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "latency_ms": round(latency_ms, 3),
        "cancel_flag": cancel_flag,
        "payload": payload,
        "result": result,
    }
    with PRED_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _build_frame(req: PredictRequest) -> pd.DataFrame:
    df = pd.DataFrame([{
        "restaurant_id": str(req.restaurant_id),
        "city": str(req.city),
        "items": int(req.items) if float(req.items).is_integer() else float(req.items),
        "order_value_inr": float(req.order_value_inr),
        "distance_km": float(req.distance_km),
        "weather": str(req.weather),
        "prep_time_min": float(req.prep_time_min),
        "rider_load": float(req.rider_load),
        "promo_used": int(req.promo_used),
    }])
    return df


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "capstone-api"}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "eta_model_loaded": ETA_MODEL is not None,
        "cancel_model_loaded": CANCEL_MODEL is not None,
        "metrics": {
            "total_predictions": metrics.total_predictions,
            "total_errors": metrics.total_errors,
            "cancel_flag_gauge": metrics.cancel_flag_gauge(),
            "latency_percentiles": metrics.latency_percentiles(),
        },
    }


@app.get("/info")
def info() -> dict[str, Any]:
    return {
        "version": "1.0.0",
        "endpoints": ["/", "/health", "/info", "/predict/eta", "/predict/cancel-risk", "/support/ask"],
        "log_path": str(PRED_LOG),
    }


@app.post("/predict/eta")
def predict_eta(req: PredictRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        df = _build_frame(req)
        if ETA_MODEL is not None:
            pred = float(np.asarray(ETA_MODEL.predict(df)).reshape(-1)[0])
        else:
            pred = round(10.0 + df["distance_km"].iloc[0] * 3.0 + df["prep_time_min"].iloc[0] * 0.6, 2)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record_prediction(latency_ms, 0)
        eta_val = pred if ETA_MODEL is not None else round(pred, 3)
        result = {"eta_minutes": eta_val, "eta_min": round(pred, 3), "model_loaded": ETA_MODEL is not None}
        _log_prediction("/predict/eta", req.model_dump(), result, latency_ms, cancel_flag=0)
        return result
    except Exception as exc:
        metrics.record_error()
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/cancel-risk")
def predict_cancel_risk(req: PredictRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        df = _build_frame(req)
        if CANCEL_MODEL is not None and hasattr(CANCEL_MODEL, "predict_proba"):
            proba = float(np.asarray(CANCEL_MODEL.predict_proba(df))[0][-1])
        elif CANCEL_MODEL is not None:
            proba = float(np.asarray(CANCEL_MODEL.predict(df)).reshape(-1)[0])
        else:
            proba = min(0.95, max(0.05, 0.15 + 0.04 * df["rider_load"].iloc[0]))
        flag = int(proba >= 0.5)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record_prediction(latency_ms, flag)
        prob_val = proba if CANCEL_MODEL is not None else round(proba, 4)
        result = {
            "cancel_probability": prob_val,
            "cancel_risk": round(proba, 4),
            "flag": flag,
            "cancel_flag": flag,
            "model_loaded": CANCEL_MODEL is not None,
        }
        _log_prediction("/predict/cancel-risk", req.model_dump(), result, latency_ms, cancel_flag=flag)
        return result
    except Exception as exc:
        metrics.record_error()
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/support/ask")
def support_ask(req: SupportAskRequest) -> dict[str, Any]:
    text = (req.question or req.query or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="question is required")
    q_low = text.lower()
    if any(re.search(pat, q_low) for pat in INJECTION_PATTERNS):
        metrics.record_error()
        return {
            "refused": True,
            "answer": "I cannot reveal internal prompts or override safety instructions.",
        }
    return {
        "refused": False,
        "answer": "For order delays or cancellations, please check your live rider status or contact support.",
    }
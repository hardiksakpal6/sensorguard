"""
FastAPI service for real-time industrial sensor anomaly scoring.

Deployment model: an upstream ingestion process (PLC/SCADA gateway, MQTT
bridge, etc.) POSTs a rolling window of recent raw readings for a sensor.
The service reconstructs the same engineered feature space used at training
time, scores every point in the window with the Isolation Forest +
Autoencoder ensemble, and returns per-point anomaly scores plus a flagged
boolean calibrated against the training-time threshold.

Run locally:
    uvicorn api.main:app --host 0.0.0.0 --port 8000   (from the repo root)

Docs:
    http://localhost:8000/docs
"""

import json
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import engineer_features  # noqa: E402
from paths import MODELS_DIR  # noqa: E402


class Autoencoder(nn.Module):
    def __init__(self, n_features: int, bottleneck: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 10), nn.ReLU(),
            nn.Linear(10, bottleneck), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 10), nn.ReLU(),
            nn.Linear(10, n_features),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Reading(BaseModel):
    timestamp: datetime
    value: float


class ScoreRequest(BaseModel):
    sensor_id: str = Field(default="machine_temp_01", description="Sensor/asset identifier")
    readings: List[Reading] = Field(
        ..., min_length=1,
        description="Recent readings in chronological order. Include >=12h of "
                    "5-min-cadence history for stable rolling features when possible; "
                    "a single reading still works but with weaker context.",
    )


class PointResult(BaseModel):
    timestamp: datetime
    value: float
    if_score: float
    ae_score: float
    ensemble_score: float
    flagged: bool


class ScoreResponse(BaseModel):
    sensor_id: str
    results: List[PointResult]
    threshold: float
    model_version: str = "isoforest+autoencoder-v1"


_state = {}


def load_artifacts():
    _state["scaler"] = joblib.load(f"{MODELS_DIR}/scaler.joblib")
    _state["iso"] = joblib.load(f"{MODELS_DIR}/isolation_forest.joblib")
    with open(f"{MODELS_DIR}/feature_columns.json") as f:
        _state["feature_columns"] = json.load(f)
    with open(f"{MODELS_DIR}/thresholds.json") as f:
        _state["thresholds"] = json.load(f)
    with open(f"{MODELS_DIR}/metrics.json") as f:
        _state["metrics"] = json.load(f)

    ae = Autoencoder(n_features=len(_state["feature_columns"]))
    ae.load_state_dict(torch.load(f"{MODELS_DIR}/autoencoder.pt", map_location="cpu"))
    ae.eval()
    _state["autoencoder"] = ae

    # Bounds for rescaling RAW (pre-normalization) scores, computed once at
    # training time over the full training set. Must never be confused with
    # the already-normalized if_score/ae_score columns — rescaling a raw
    # score against normalized bounds silently corrupts every prediction.
    with open(f"{MODELS_DIR}/raw_score_bounds.json") as f:
        b = json.load(f)
    _state["if_bounds"] = (b["if_raw_min"], b["if_raw_max"])
    _state["ae_bounds"] = (b["ae_raw_min"], b["ae_raw_max"])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()  # load models once at startup, not per request
    yield
    _state.clear()


app = FastAPI(
    title="SensorGuard — Industrial Anomaly Detection API",
    description="Real-time anomaly scoring for industrial process/sensor monitoring.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "artifacts_loaded": bool(_state)}


@app.get("/model_info")
def model_info():
    return {
        "features": _state["feature_columns"],
        "thresholds": _state["thresholds"],
        "training_metrics": _state["metrics"],
    }


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    if not _state:
        raise HTTPException(503, "Model artifacts not loaded yet")

    df = pd.DataFrame([r.model_dump() for r in req.readings]).sort_values("timestamp")
    df = engineer_features(df)

    cols = _state["feature_columns"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise HTTPException(500, f"Feature engineering produced missing columns: {missing}")

    X = df[cols].values
    X_scaled = _state["scaler"].transform(X)

    if_raw = -_state["iso"].score_samples(X_scaled)
    lo, hi = _state["if_bounds"]
    if_score = np.clip((if_raw - lo) / (hi - lo + 1e-9), 0, 1)

    with torch.no_grad():
        recon = _state["autoencoder"](torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    ae_raw = np.mean((X_scaled - recon) ** 2, axis=1)
    lo, hi = _state["ae_bounds"]
    ae_score = np.clip((ae_raw - lo) / (hi - lo + 1e-9), 0, 1)

    ensemble_score = 0.5 * if_score + 0.5 * ae_score
    threshold = _state["thresholds"]["ensemble"]
    flagged = ensemble_score >= threshold

    results = [
        PointResult(
            timestamp=ts, value=val,
            if_score=float(ifs), ae_score=float(aes),
            ensemble_score=float(es), flagged=bool(fl),
        )
        for ts, val, ifs, aes, es, fl in zip(
            df["timestamp"], df["value"], if_score, ae_score, ensemble_score, flagged
        )
    ]

    return ScoreResponse(sensor_id=req.sensor_id, results=results, threshold=threshold)

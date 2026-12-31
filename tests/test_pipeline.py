"""Tests for feature engineering, labeling, and the serving API.

Run from the repo root:  pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from api.main import app  # noqa: E402
from features import FEATURE_COLUMNS, build_dataset, engineer_features, load_raw  # noqa: E402
from labels import label_series, load_windows  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager runs the startup (lifespan) hook
        yield c


def window(raw, center_ts, history=300, after=10):
    i = raw.index[raw["timestamp"] == pd.Timestamp(center_ts)][0]
    sub = raw.iloc[i - history: i + after].copy()
    sub["timestamp"] = sub["timestamp"].astype(str)
    return sub.to_dict(orient="records")


# ---------- Features ----------

def test_features_complete_and_finite():
    df = build_dataset()
    assert list(df[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert np.isfinite(df[FEATURE_COLUMNS].to_numpy()).all()


def test_windowed_features_match_full_series(raw):
    """Serving computes features on a request window; with enough history the
    result must equal the training-time (full-series) features exactly."""
    full = engineer_features(raw)
    i = raw.index[raw["timestamp"] == pd.Timestamp("2014-01-10 12:00:00")][0]
    sub = engineer_features(raw.iloc[i - 300: i + 1].reset_index(drop=True))
    np.testing.assert_allclose(
        sub[FEATURE_COLUMNS].iloc[-1].to_numpy(),
        full.loc[i, FEATURE_COLUMNS].to_numpy(),
        rtol=1e-9, atol=1e-9,
    )


# ---------- Labels ----------

def test_four_ground_truth_incidents():
    assert len(load_windows()) == 4


def test_labels_are_binary_and_minority(raw):
    labels = label_series(raw["timestamp"])
    assert set(labels.unique()) <= {0, 1}
    assert 0 < labels.mean() < 0.2  # anomalies are rare


# ---------- API ----------

def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "artifacts_loaded": True}


def test_model_info(client):
    info = client.get("/model_info").json()
    assert info["features"] == FEATURE_COLUMNS
    assert 0 < info["thresholds"]["ensemble"] < 1


def test_normal_operation_not_flagged(client, raw):
    res = client.post("/score", json={"readings": window(raw, "2014-01-10 12:00:00")})
    assert res.status_code == 200
    last_100 = res.json()["results"][-100:]
    assert sum(p["flagged"] for p in last_100) == 0


def test_temperature_surge_is_flagged(client, raw):
    """The sharp Feb 9 2014 temperature surge, inside the last incident window
    (about 21 hours after the labelled failure time)."""
    res = client.post("/score", json={"readings": window(raw, "2014-02-09 14:00:00")})
    flagged = [p for p in res.json()["results"] if p["flagged"]]
    assert any(p["timestamp"].startswith("2014-02-09T12:00") for p in flagged)


def test_scores_bounded(client, raw):
    res = client.post("/score", json={"readings": window(raw, "2013-12-16 12:00:00")})
    for p in res.json()["results"]:
        assert 0.0 <= p["ensemble_score"] <= 1.0


def test_empty_request_rejected(client):
    assert client.post("/score", json={"readings": []}).status_code == 422


# ---------- Dashboard ----------

def test_dashboard_is_self_contained():
    """The dashboard must not depend on a CDN for its charts (blocked by
    ad-blockers / offline use) — Chart.js is bundled in dashboard/vendor/."""
    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert '<script src="vendor/chart.umd.js"></script>' in html
    assert "cdnjs.cloudflare.com" not in html
    assert (ROOT / "dashboard" / "vendor" / "chart.umd.js").stat().st_size > 100_000
    assert (ROOT / "dashboard" / "payload.js").exists()

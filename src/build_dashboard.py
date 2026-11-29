"""Regenerates dashboard/payload.js from the latest training run. Run after train.py."""

import json

import pandas as pd

from paths import DASHBOARD_DIR, LABELS_PATH, MODELS_DIR, RESULTS_PATH

RESULTS = RESULTS_PATH
WINDOWS = LABELS_PATH
METRICS = MODELS_DIR / "metrics.json"
THRESHOLDS = MODELS_DIR / "thresholds.json"
OUT = DASHBOARD_DIR / "payload.js"

DISPLAY_STEP = 12  # 12 * 5min = 1h cadence for the dashboard chart


def main():
    res = pd.read_csv(RESULTS)
    windows_raw = json.load(open(WINDOWS))[
        "realKnownCause/machine_temperature_system_failure.csv"
    ]
    metrics = json.load(open(METRICS))
    thresholds = json.load(open(THRESHOLDS))

    trend = res.iloc[::DISPLAY_STEP][["timestamp", "value", "ensemble_score", "flagged"]]

    payload = {
        "trend": trend.to_dict(orient="records"),
        "windows": [[str(pd.Timestamp(a)), str(pd.Timestamp(b))] for a, b in windows_raw],
        "metrics": metrics,
        "thresholds": thresholds,
        "meta": {
            "sensor_name": "Internal Component Temperature",
            "asset": "Large Industrial Machine — Unit 07",
            "source": "NAB (Numenta Anomaly Benchmark), realKnownCause/machine_temperature_system_failure.csv",
            "cadence_minutes_raw": 5,
            "cadence_minutes_display": DISPLAY_STEP * 5,
            "n_points_total": int(len(res)),
            "n_incidents": len(windows_raw),
            "start": str(res["timestamp"].iloc[0]),
            "end": str(res["timestamp"].iloc[-1]),
        },
    }

    with open(OUT, "w") as f:
        f.write("const SENSORGUARD_DATA = " + json.dumps(payload) + ";")
    print(f"Wrote {OUT} ({len(trend)} display points, {len(windows_raw)} incident windows)")


if __name__ == "__main__":
    main()

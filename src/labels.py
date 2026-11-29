"""Builds a point-wise anomaly label vector from NAB's labeled incident windows."""

import json

import pandas as pd

from paths import LABELS_PATH
KEY = "realKnownCause/machine_temperature_system_failure.csv"


def load_windows(path: str = LABELS_PATH, key: str = KEY):
    with open(path) as f:
        raw = json.load(f)
    windows = raw[key]
    return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in windows]


def label_series(timestamps: pd.Series, windows=None) -> pd.Series:
    if windows is None:
        windows = load_windows()
    labels = pd.Series(0, index=timestamps.index)
    for start, end in windows:
        labels[(timestamps >= start) & (timestamps <= end)] = 1
    return labels

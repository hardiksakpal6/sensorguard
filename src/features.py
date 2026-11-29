"""
Feature engineering for industrial sensor anomaly detection.

Source data: NAB 'machine_temperature_system_failure' dataset — real temperature
readings (5-minute cadence) from an internal component of a large industrial
machine, publicly released by Numenta as part of the Numenta Anomaly Benchmark.
Four ground-truth incident windows are provided (two planned shutdowns, one
early warning period, and the catastrophic failure itself on 2014-02-09).

A single temperature channel is turned into a multivariate feature space the
way a real condition-monitoring system would: rolling statistics at multiple
horizons, rate-of-change, volatility, and cyclical time-of-day/day-of-week
encodings. This is what lets a classical/unsupervised model detect drift,
stuck sensors, and abnormal volatility — not just threshold breaches.
"""

import numpy as np
import pandas as pd

from paths import RAW_PATH


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    v = out["value"]

    # Short/medium/long rolling windows (5-min cadence -> 1h/3h/12h)
    for window, label in [(12, "1h"), (36, "3h"), (144, "12h")]:
        out[f"roll_mean_{label}"] = v.rolling(window, min_periods=1).mean()
        out[f"roll_std_{label}"] = v.rolling(window, min_periods=1).std().fillna(0)

    # Rate of change / momentum
    out["diff_1"] = v.diff().fillna(0)
    out["diff_1h"] = v.diff(12).fillna(0)
    out["pct_change_1h"] = v.pct_change(12).fillna(0).replace([np.inf, -np.inf], 0)

    # Deviation from local baseline (captures drift away from "normal" operating band)
    out["dev_from_12h_mean"] = v - out["roll_mean_12h"]

    # Cyclical time encodings (industrial processes often have diurnal/weekly patterns)
    out["hour"] = out["timestamp"].dt.hour
    out["dow"] = out["timestamp"].dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7)

    out = out.drop(columns=["hour", "dow"])
    return out


FEATURE_COLUMNS = [
    "value",
    "roll_mean_1h", "roll_std_1h",
    "roll_mean_3h", "roll_std_3h",
    "roll_mean_12h", "roll_std_12h",
    "diff_1", "diff_1h", "pct_change_1h",
    "dev_from_12h_mean",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


def build_dataset(path: str = RAW_PATH) -> pd.DataFrame:
    df = load_raw(path)
    df = engineer_features(df)
    return df


if __name__ == "__main__":
    df = build_dataset()
    print(df.shape)
    print(df[FEATURE_COLUMNS].describe().T)

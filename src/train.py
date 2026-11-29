"""
Trains an anomaly-detection ensemble (Isolation Forest + PyTorch autoencoder)
on the engineered industrial sensor features, evaluates against NAB's
ground-truth incident windows, and persists all artifacts needed to serve
the model in production.

Design choice: this is trained SEMI-SUPERVISED, the way real condition
monitoring systems are built in practice. We never train on labeled
anomalies — only on periods known to be normal operation. Labels are used
only for evaluation and threshold calibration, which mirrors how a plant
would validate a detector against a handful of historical incident logs.
"""

import json
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_COLUMNS, build_dataset  # noqa: E402
from labels import label_series, load_windows  # noqa: E402
from paths import MLFLOW_URI, MODELS_DIR, RESULTS_PATH  # noqa: E402


torch.manual_seed(42)
np.random.seed(42)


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


def window_detected(windows, flagged_timestamps) -> float:
    """Fraction of ground-truth incident windows with >=1 flagged point inside."""
    if not windows:
        return float("nan")
    hits = 0
    for start, end in windows:
        mask = (flagged_timestamps >= start) & (flagged_timestamps <= end)
        if mask.any():
            hits += 1
    return hits / len(windows)


def main():
    df = build_dataset()
    labels = label_series(df["timestamp"])
    windows = load_windows()

    X = df[FEATURE_COLUMNS].values
    train_mask = (labels == 0).values

    scaler = StandardScaler().fit(X[train_mask])
    X_scaled = scaler.transform(X)
    X_train = X_scaled[train_mask]

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("sensor-anomaly-detection")

    with mlflow.start_run(run_name="isoforest_autoencoder_ensemble"):
        n_train, n_total = X_train.shape[0], X_scaled.shape[0]
        mlflow.log_params({
            "n_train_rows": n_train,
            "n_total_rows": n_total,
            "n_features": len(FEATURE_COLUMNS),
            "contamination_target": 0.03,
        })

        # ---- Model 1: Isolation Forest ----
        iso = IsolationForest(
            n_estimators=300, contamination=0.03, random_state=42, n_jobs=-1
        )
        iso.fit(X_train)
        if_raw = -iso.score_samples(X_scaled)  # higher = more anomalous
        if_score = (if_raw - if_raw.min()) / (if_raw.max() - if_raw.min())

        # ---- Model 2: PyTorch Autoencoder ----
        device = "cpu"
        model = Autoencoder(n_features=X_scaled.shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = nn.MSELoss()

        X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
        X_all_t = torch.tensor(X_scaled, dtype=torch.float32).to(device)

        epochs, batch_size = 60, 64
        n = X_train_t.shape[0]
        model.train()
        for epoch in range(epochs):
            perm = torch.randperm(n)
            epoch_loss = 0.0
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                batch = X_train_t[idx]
                opt.zero_grad()
                recon = model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(idx)
            if epoch % 10 == 0 or epoch == epochs - 1:
                mlflow.log_metric("ae_train_mse", epoch_loss / n, step=epoch)

        model.eval()
        with torch.no_grad():
            recon_all = model(X_all_t).numpy()
        ae_raw = np.mean((X_scaled - recon_all) ** 2, axis=1)
        ae_score = (ae_raw - ae_raw.min()) / (ae_raw.max() - ae_raw.min())

        # ---- Ensemble ----
        ensemble_score = 0.5 * if_score + 0.5 * ae_score

        # ---- Threshold calibration on TRAIN (normal) distribution ----
        thresholds = {
            "isolation_forest": float(np.percentile(if_score[train_mask], 99)),
            "autoencoder": float(np.percentile(ae_score[train_mask], 99)),
            "ensemble": float(np.percentile(ensemble_score[train_mask], 99)),
        }

        results = df[["timestamp", "value"]].copy()
        results["label"] = labels.values
        results["if_score"] = if_score
        results["ae_score"] = ae_score
        results["ensemble_score"] = ensemble_score
        results["flagged"] = (ensemble_score >= thresholds["ensemble"]).astype(int)
        results.to_csv(RESULTS_PATH, index=False)

        # ---- Evaluation vs ground truth ----
        metrics = {}
        for name, score in [("if", if_score), ("ae", ae_score), ("ensemble", ensemble_score)]:
            try:
                metrics[f"{name}_roc_auc"] = roc_auc_score(labels, score)
            except ValueError:
                metrics[f"{name}_roc_auc"] = float("nan")

        p, r, f1, _ = precision_recall_fscore_support(
            labels, results["flagged"], average="binary", zero_division=0
        )
        metrics["ensemble_point_precision"] = p
        metrics["ensemble_point_recall"] = r
        metrics["ensemble_point_f1"] = f1

        flagged_ts = results.loc[results["flagged"] == 1, "timestamp"]
        metrics["incident_window_recall"] = window_detected(windows, flagged_ts)
        metrics["n_flagged_points"] = int(results["flagged"].sum())
        metrics["n_incident_windows"] = len(windows)

        mlflow.log_metrics({k: v for k, v in metrics.items() if v == v})  # skip NaN

        # ---- Persist artifacts for serving ----
        joblib.dump(scaler, f"{MODELS_DIR}/scaler.joblib")
        joblib.dump(iso, f"{MODELS_DIR}/isolation_forest.joblib")
        torch.save(model.state_dict(), f"{MODELS_DIR}/autoencoder.pt")
        with open(f"{MODELS_DIR}/feature_columns.json", "w") as f:
            json.dump(FEATURE_COLUMNS, f)
        with open(f"{MODELS_DIR}/thresholds.json", "w") as f:
            json.dump(thresholds, f)
        # Raw (pre-normalization) score bounds — required to rescale new points
        # consistently with training. Normalizing against already-normalized
        # bounds (a common bug) silently corrupts every score served in production.
        with open(f"{MODELS_DIR}/raw_score_bounds.json", "w") as f:
            json.dump({
                "if_raw_min": float(if_raw.min()), "if_raw_max": float(if_raw.max()),
                "ae_raw_min": float(ae_raw.min()), "ae_raw_max": float(ae_raw.max()),
            }, f)
        with open(f"{MODELS_DIR}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        mlflow.log_artifact(f"{MODELS_DIR}/metrics.json")

        print(json.dumps(metrics, indent=2))
        print(f"\nThresholds: {thresholds}")
        print(f"\nArtifacts saved to {MODELS_DIR}")
        print(f"Scored results saved to {RESULTS_PATH}")
        print("Run `python src/build_dashboard.py` to refresh the dashboard payload.")


if __name__ == "__main__":
    main()
